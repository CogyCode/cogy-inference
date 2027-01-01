use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Map, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::answer::{Answer, Part};
use crate::image::{Picture, decode};
use crate::model::{Model, Options, Steps};
use crate::pool::Traffic;
use crate::profile::Profiles;
use crate::sample::{Sampler, Sampling};
use crate::text::{Prompt, Text, pictures};

const MARKED_EVERY: usize = 4;
const MOST_PICTURES: usize = 32;
const MOST_WAITING: usize = 32;

pub struct Job {
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub settings: Map<String, Value>,
    pub sampling: Sampling,
    pub longest: Option<usize>,
    pub stops: Vec<String>,
    pub profile: Option<String>,
    pub events: UnboundedSender<Event>,
}

#[derive(Debug)]
pub enum Event {
    Part(Part),
    Done { reason: &'static str, prompt: usize, cached: usize, completion: usize, reading: f64, writing: f64, guessed: usize, accepted: usize },
    Refused(String),
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct Loaded {
    pub context: usize,
    pub sampling: Sampling,
    pub profiles: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub busy: bool,
    pub held: usize,
    pub answered: usize,
    pub reading: f64,
    pub writing: f64,
    pub steps: [Steps; 2],
    pub traffic: Option<Traffic>,
}

pub struct Worker {
    pub loaded: Loaded,
    pub status: Arc<Mutex<Status>>,
    asked: mpsc::Sender<Asked>,
    stopping: Arc<AtomicBool>,
    waiting: Arc<AtomicUsize>,
}

enum Asked {
    Job(Box<Job>),
    Stop(mpsc::Sender<Result<()>>),
}

pub struct Stopper {
    asked: mpsc::Sender<Asked>,
    stopping: Arc<AtomicBool>,
}

impl Stopper {
    pub fn stop(&self) -> Result<()> {
        self.stopping.store(true, Ordering::Relaxed);
        let (done, stopped) = mpsc::channel();
        self.asked.send(Asked::Stop(done)).map_err(|_| anyhow!("the model thread has stopped"))?;
        stopped.recv().context("the model thread has stopped")?
    }
}

impl Worker {
    pub fn start(folder: PathBuf, options: Options) -> Result<Self> {
        let (asked, queue) = mpsc::channel();
        let stopping = Arc::new(AtomicBool::new(false));
        let halt = stopping.clone();
        let waiting = Arc::new(AtomicUsize::new(0));
        let taken = waiting.clone();
        let (ready, opened) = mpsc::channel();
        let status = Arc::new(Mutex::new(Status::default()));
        let shown = status.clone();
        thread::Builder::new().name("model".into()).spawn(move || {
            let (mut engine, loaded) = match Engine::open(&folder, &options, halt) {
                Ok(made) => made,
                Err(error) => return drop(ready.send(Err(error))),
            };
            if ready.send(Ok(loaded)).is_ok() {
                queue.into_iter().for_each(|asked| {
                    let job = match asked {
                        Asked::Job(job) => {
                            taken.fetch_sub(1, Ordering::Relaxed);
                            *job
                        }
                        Asked::Stop(done) => return drop(done.send(engine.model.store())),
                    };
                    shown.lock().unwrap_or_else(|e| e.into_inner()).busy = true;
                    let events = job.events.clone();
                    if catch_unwind(AssertUnwindSafe(|| engine.answer(job))).is_err() {
                        engine.model.reset();
                        drop(events.send(Event::Failed("the engine could not process this request".into())));
                    }
                    *shown.lock().unwrap_or_else(|e| e.into_inner()) = engine.status();
                });
            }
        })?;
        let loaded = opened.recv().context("the model thread stopped while loading")??;
        Ok(Self { loaded, status, asked, stopping, waiting })
    }

    pub fn ask(&self, job: Job) -> Result<()> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        self.asked.send(Asked::Job(Box::new(job))).map_err(|_| anyhow!("the model thread has stopped"))
    }

    pub fn is_full(&self) -> bool {
        self.waiting.load(Ordering::Relaxed) >= MOST_WAITING
    }

    pub fn stopper(&self) -> Stopper {
        Stopper { asked: self.asked.clone(), stopping: self.stopping.clone() }
    }
}

pub fn next(model: &mut Model, sampler: &mut Sampler, token: u32, longest: usize) -> Result<Vec<u32>> {
    let mut tokens = vec![token];
    if model.drafts() && longest > 1 {
        tokens.extend(model.guess(token, longest - 1)?);
    }
    if tokens.len() == 1 {
        return Ok(vec![sampler.pick(&model.feed(&tokens)?)]);
    }
    let logits = model.check(&tokens)?;
    let mut picked = Vec::with_capacity(tokens.len());
    for (i, row) in logits.floats(tokens.len() * model.config.vocabulary).chunks_exact(model.config.vocabulary).enumerate() {
        let token = sampler.pick(row);
        picked.push(token);
        if tokens.get(i + 1) != Some(&token) || model.config.stops.contains(&token) {
            break;
        }
    }
    model.keep(picked.len())?;
    Ok(picked)
}

struct Engine {
    stopping: Arc<AtomicBool>,
    model: Model,
    text: Text,
    answered: usize,
    speeds: [f64; 2],
    profiles: Option<Profiles>,
    profile: Option<String>,
}

fn defaults(folder: &Path) -> Result<Sampling> {
    let path = folder.join("generation_config.json");
    let said: Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("{} cannot be read", path.display()))?)?;
    let real = |name: &str| said[name].as_f64().with_context(|| format!("{} has no {name}", path.display()));
    Ok(Sampling { temperature: real("temperature")? as f32, top_p: real("top_p")? as f32, top_k: real("top_k")? as usize, seed: None })
}

impl Engine {
    fn open(folder: &Path, options: &Options, stopping: Arc<AtomicBool>) -> Result<(Self, Loaded)> {
        let (sampling, text) = (defaults(folder)?, Text::open(folder)?);
        let profiles = options.profiles.as_deref().map(Profiles::open).transpose()?;
        let model = Model::open(folder, options)?;
        Ok((Self { stopping, model, text, answered: 0, speeds: [0.0; 2], profiles, profile: None }, Loaded { context: options.context, sampling, profiles: options.profiles.is_some() }))
    }

    fn status(&self) -> Status {
        Status {
            busy: false,
            held: self.model.tokens().len(),
            answered: self.answered,
            reading: self.speeds[0],
            writing: self.speeds[1],
            steps: self.model.steps(),
            traffic: self.model.traffic(),
        }
    }

    fn halted(&self, job: &Job) -> bool {
        let stopping = self.stopping.load(Ordering::Relaxed);
        if stopping {
            drop(job.events.send(Event::Failed("the engine is stopping".into())));
        }
        stopping
    }

    fn answer(&mut self, job: Job) {
        if self.halted(&job) {
            return;
        }
        let prompt = match self.text.prompt(&job.messages, &job.tools, &job.settings) {
            Ok(prompt) => prompt,
            Err(error) => return drop(job.events.send(Event::Refused(format!("{error:#}")))),
        };
        let prompt = match self.look(&job.messages, prompt) {
            Ok(prompt) => prompt,
            Err(error) => return drop(job.events.send(Event::Refused(format!("{error:#}")))),
        };
        let context = self.model.context();
        if prompt.tokens.len() >= context {
            let message = format!("the prompt is {} tokens and the context is {context}", prompt.tokens.len());
            return drop(job.events.send(Event::Refused(message)));
        }
        let before = self.model.usage().to_vec();
        let written = self.change_profile(job.profile.as_deref())
            .and_then(|()| self.write(&job, &prompt.tokens, prompt.thinking))
            .and_then(|()| self.learn_profile(&before));
        if let Err(error) = written {
            self.model.reset();
            drop(job.events.send(Event::Failed(format!("{error:#}"))));
        }
    }

    fn look(&mut self, messages: &[Value], prompt: Prompt) -> Result<Prompt> {
        let urls = pictures(messages)?;
        let marker = self.model.config.vision.as_ref().map(|v| v.token);
        let marked = prompt.tokens.iter().filter(|t| Some(**t) == marker).count();
        ensure!(marked == urls.len() && (urls.is_empty() || self.model.sees()), "this model cannot see these pictures");
        ensure!(urls.len() <= MOST_PICTURES, "a request can hold {MOST_PICTURES} pictures");
        let mut urls = urls.into_iter();
        let mut tokens = Vec::with_capacity(prompt.tokens.len());
        for token in &prompt.tokens {
            match (Some(*token) == marker).then(|| urls.next()).flatten() {
                Some(url) => {
                    let vision = self.model.config.vision.as_ref().context("this model cannot see pictures")?;
                    let picture = Picture::read(&decode(url)?, vision)?;
                    tokens.extend(self.model.picture_tokens(&picture)?);
                }
                None => tokens.push(*token),
            }
        }
        self.model.forget_pictures(&tokens);
        Ok(Prompt { tokens, thinking: prompt.thinking })
    }

    fn change_profile(&mut self, name: Option<&str>) -> Result<()> {
        let (Some(name), Some(profiles)) = (name, &self.profiles) else {
            self.profile = None;
            return Ok(());
        };
        if self.profile.as_deref() != Some(name) {
            if let Some(uses) = profiles.read(name, self.model.usage().len())? {
                self.model.prepare(&uses)?;
            }
            self.profile = Some(name.into());
        }
        Ok(())
    }

    fn learn_profile(&self, before: &[u64]) -> Result<()> {
        let (Some(name), Some(profiles)) = (&self.profile, &self.profiles) else { return Ok(()) };
        let uses: Vec<u64> = self.model.usage().iter().zip(before).map(|(now, before)| now - before).collect();
        profiles.learn(name, &uses)
    }

    fn write(&mut self, job: &Job, prompt: &[u32], thinking: bool) -> Result<()> {
        let began = Instant::now();
        let cached = self.model.resume(prompt)?;
        let mut logits = Vec::new();
        let (chunk, grain, stride) = (self.model.chunk(), self.model.grain(), self.model.stride());
        let fresh = &prompt[cached..];
        let (whole, tail) = fresh.split_at(fresh.len().saturating_sub(1) / grain * grain);
        let mut read = 0;
        for part in whole.chunks(stride).chain([tail]) {
            if self.halted(job) {
                return Ok(());
            }
            if job.events.is_closed() {
                return Ok(());
            }
            if read > 0 && (read == whole.len() || (read / chunk).is_multiple_of(MARKED_EVERY)) {
                self.model.mark();
            }
            read += part.len();
            self.model.expect_more(fresh.len() - read);
            logits = self.model.feed(part)?;
        }
        self.model.mark();
        let reading = began.elapsed().as_secs_f64();
        self.speeds[0] = (prompt.len() - cached) as f64 / reading;
        let steps = self.model.steps();
        let began = Instant::now();
        ensure!(!logits.is_empty(), "the prompt is empty");
        let room = self.model.context() - prompt.len();
        let longest = job.longest.map_or(room, |n| n.min(room));
        let mut sampler = Sampler::new(job.sampling);
        let mut answer = Answer::new(&self.text, &job.tools, &job.stops, thinking);
        let mut completion = 0;
        let mut reason = "length";
        let mut ready = VecDeque::from([sampler.pick(&logits)]);
        'writing: while let Some(token) = ready.pop_front() {
            completion += 1;
            if self.model.config.stops.contains(&token) {
                ensure!(!answer.calling(), "the model stopped inside a tool call");
                reason = if answer.called() { "tool_calls" } else { "stop" };
                break;
            }
            let read = answer.push(token)?;
            for part in read.parts {
                if job.events.send(Event::Part(part)).is_err() {
                    break 'writing;
                }
            }
            if read.stopped {
                reason = "stop";
                break;
            }
            if self.halted(job) {
                return Ok(());
            }
            if job.events.is_closed() || completion == longest {
                break;
            }
            if ready.is_empty() {
                ready.extend(next(&mut self.model, &mut sampler, token, longest - completion)?);
            }
        }
        if let Some(part) = answer.finish() {
            drop(job.events.send(Event::Part(part)));
        }
        self.answered += 1;
        let writing = began.elapsed().as_secs_f64();
        self.speeds[1] = completion as f64 / writing;
        let count = |of: fn(&Steps) -> usize| self.model.steps().iter().map(of).sum::<usize>() - steps.iter().map(of).sum::<usize>();
        let (guessed, accepted) = (count(|s| s.guessed), count(|s| s.accepted));
        println!("done: {} tokens in, {cached} cached, {completion} out, read at {:.0} tok/s in {reading:.2} s, wrote at {:.1} tok/s, {accepted} of {guessed} guesses kept",
            prompt.len(), self.speeds[0], self.speeds[1]);
        drop(job.events.send(Event::Done { reason, prompt: prompt.len(), cached, completion, reading, writing, guessed, accepted }));
        Ok(())
    }
}
