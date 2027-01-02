use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Map, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::answer::{Answer, Part};
use crate::image::{Picture, decode};
use crate::model::{Model, Neural, Options, Steps};
use crate::pool::Traffic;
use crate::profile::Profiles;
use crate::sample::{Sampler, Sampling};
use crate::text::{Prompt, Text, pictures};

const MARKED_EVERY: usize = 4;
const MOST_PICTURES: usize = 32;
const MOST_WAITING: usize = 32;
const ANSWER_ROOM: usize = 4096;
const STEP_ROOM: usize = 64;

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
    pub slots: usize,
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
    pub neural: Option<Neural>,
    pub slots: usize,
    pub active: usize,
    pub waiting: usize,
    pub memory: [usize; 2],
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
                engine.serve(&queue, &taken, &shown);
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
    text: Arc<Text>,
    answered: usize,
    speeds: [f64; 2],
    profiles: Option<Profiles>,
    profile: Option<String>,
    active: Vec<Running>,
    waiting: VecDeque<Waiting>,
    used: Vec<usize>,
    clock: usize,
    replaced: Option<(usize, usize)>,
}

struct Waiting {
    job: Job,
    tokens: Vec<u32>,
    thinking: bool,
}

struct Writing {
    began: Instant,
    sampler: Sampler,
    answer: Answer,
    ready: VecDeque<u32>,
    completion: usize,
    longest: usize,
}

struct Running {
    seat: usize,
    job: Job,
    prompt: Vec<u32>,
    thinking: bool,
    cached: usize,
    read: usize,
    began: Instant,
    reading: f64,
    writing: Option<Writing>,
    guessed: usize,
    accepted: usize,
    before: Vec<u64>,
    finished: Option<(&'static str, usize, f64)>,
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
        let used = vec![0; model.slots()];
        Ok((Self { stopping, model, text: Arc::new(text), answered: 0, speeds: [0.0; 2], profiles, profile: None, active: Vec::new(), waiting: VecDeque::new(), used, clock: 0, replaced: None }, Loaded { context: options.context, sampling, profiles: options.profiles.is_some(), slots: options.slots }))
    }

    fn status(&self) -> Status {
        Status {
            busy: !self.active.is_empty() || !self.waiting.is_empty(),
            slots: self.model.slots(),
            active: self.active.len(),
            waiting: self.waiting.len(),
            memory: self.model.memory(),
            held: self.model.tokens().len(),
            answered: self.answered,
            reading: self.speeds[0],
            writing: self.speeds[1],
            steps: self.model.steps(),
            traffic: self.model.traffic(),
            neural: self.model.neural(),
        }
    }

    fn serve(&mut self, queue: &mpsc::Receiver<Asked>, taken: &AtomicUsize, shown: &Mutex<Status>) {
        let mut paused = Duration::ZERO;
        let mut reader = 0;
        loop {
            let idle = self.active.is_empty() && self.waiting.is_empty();
            let mut asked = if idle {
                match queue.recv() {
                    Ok(asked) => Some(asked),
                    Err(_) => return,
                }
            } else {
                queue.try_recv().ok()
            };
            while let Some(next) = asked {
                match next {
                    Asked::Job(job) => {
                        shown.lock().unwrap_or_else(|e| e.into_inner()).busy = true;
                        if !self.prepare(*job) {
                            taken.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    Asked::Stop(done) => {
                        self.abandon("the engine is stopping", taken);
                        return drop(done.send(self.model.store_all()));
                    }
                }
                asked = queue.try_recv().ok();
            }
            if self.stopping.load(Ordering::Relaxed) {
                self.abandon("the engine is stopping", taken);
                continue;
            }
            while let Some(next) = self.waiting.pop_front() {
                let Some(seat) = self.choose(&next.tokens) else {
                    self.waiting.push_front(next);
                    break;
                };
                taken.fetch_sub(1, Ordering::Relaxed);
                self.admit(next, seat);
            }
            self.show(shown);
            let began = Instant::now();
            loop {
                for at in (0..self.active.len()).rev() {
                    if self.active[at].writing.is_some() {
                        self.turn(at);
                    }
                }
                let more = self.active.iter().any(|r| r.writing.is_some()) && self.active.iter().any(|r| r.writing.is_none());
                if !more || began.elapsed() >= paused || self.stopping.load(Ordering::Relaxed) {
                    break;
                }
            }
            let readers: Vec<usize> = (0..self.active.len()).filter(|at| self.active[*at].writing.is_none()).collect();
            paused = Duration::ZERO;
            if !readers.is_empty() {
                reader += 1;
                let began = Instant::now();
                let left = |at: &usize| self.active[*at].prompt.len() - self.active[*at].cached - self.active[*at].read;
                let short = readers.iter().copied().filter(|at| left(at) <= self.model.grain()).min_by_key(left);
                self.turn(short.unwrap_or(readers[reader % readers.len()]));
                paused = began.elapsed();
            }
            self.show(shown);
        }
    }

    fn show(&self, shown: &Mutex<Status>) {
        *shown.lock().unwrap_or_else(|e| e.into_inner()) = self.status();
    }

    fn abandon(&mut self, why: &str, taken: &AtomicUsize) {
        for running in self.active.drain(..) {
            drop(running.job.events.send(Event::Failed(why.into())));
        }
        for waiting in self.waiting.drain(..) {
            taken.fetch_sub(1, Ordering::Relaxed);
            drop(waiting.job.events.send(Event::Failed(why.into())));
        }
    }

    fn prepare(&mut self, job: Job) -> bool {
        let events = job.events.clone();
        let read = catch_unwind(AssertUnwindSafe(|| -> Result<Prompt> {
            let prompt = self.text.prompt(&job.messages, &job.tools, &job.settings)?;
            let prompt = self.look(&job.messages, prompt)?;
            let context = self.model.context();
            ensure!(!prompt.tokens.is_empty(), "the prompt is empty");
            ensure!(prompt.tokens.len() < context, "the prompt is {} tokens and the context is {context}", prompt.tokens.len());
            Ok(prompt)
        }));
        match read {
            Ok(Ok(prompt)) => {
                self.waiting.push_back(Waiting { job, tokens: prompt.tokens, thinking: prompt.thinking });
                return true;
            }
            Ok(Err(error)) => drop(events.send(Event::Refused(format!("{error:#}")))),
            Err(_) => drop(events.send(Event::Failed("the engine could not process this request".into()))),
        }
        false
    }

    fn is_busy(&self, seat: usize) -> bool {
        self.active.iter().any(|running| running.seat == seat)
    }

    fn choose(&mut self, prompt: &[u32]) -> Option<usize> {
        self.replaced = None;
        let idle: Vec<usize> = (0..self.model.slots()).filter(|seat| !self.is_busy(*seat)).collect();
        let best = idle.iter().copied().max_by_key(|seat| self.model.reach(*seat, prompt))?;
        let reach = self.model.reach(best, prompt);
        let empty = idle.iter().copied().filter(|seat| self.model.length(*seat) == 0).min_by_key(|seat| !self.model.is_open(*seat));
        let oldest = idle.iter().copied().min_by_key(|seat| self.used[*seat])?;
        let seat = if reach > 0 && reach * 2 >= self.model.length(best) {
            best
        } else if let Some((old, at)) = idle.iter().find_map(|seat| Some((*seat, self.model.changed_at(*seat, prompt)?))) {
            self.replaced = Some((old, at));
            old
        } else {
            empty.unwrap_or(oldest)
        };
        let wanted = (prompt.len() + ANSWER_ROOM).min(self.model.context());
        (self.clear_for(seat, wanted) || self.active.is_empty()).then_some(seat)
    }

    fn clear_for(&mut self, seat: usize, tokens: usize) -> bool {
        while !self.model.fits(seat, tokens) {
            let idle = (0..self.model.slots()).filter(|other| *other != seat && !self.is_busy(*other) && self.model.is_open(*other));
            let Some(oldest) = idle.min_by_key(|other| self.used[*other]) else { return false };
            let left = if oldest == self.model.seat() { self.model.sit(seat) } else { Ok(()) };
            if let Err(error) = left.and_then(|_| self.model.leave(oldest)) {
                eprintln!("a conversation could not be saved: {error:#}");
            }
        }
        true
    }

    fn admit(&mut self, next: Waiting, seat: usize) {
        let Waiting { job, tokens, thinking } = next;
        let events = job.events.clone();
        let began = Instant::now();
        let before = self.model.usage().to_vec();
        let ready = catch_unwind(AssertUnwindSafe(|| -> Result<usize> {
            self.change_profile(job.profile.as_deref())?;
            self.model.sit(seat)?;
            if let Some((old, at)) = self.replaced.take().filter(|(old, _)| *old == seat) {
                let message = self.text.message_of(&tokens[..at]).map_or(String::new(), |n| format!(", in message {}", n + 1));
                println!("read again: this conversation changed at token {at} of {}{message}", self.model.length(old));
                self.model.reset();
            }
            let cached = self.model.resume(&tokens)?;
            self.model.reserve(tokens.len() + 1)?;
            Ok(cached)
        }));
        self.clock += 1;
        self.used[seat] = self.clock;
        match ready {
            Ok(Ok(cached)) => self.active.push(Running { seat, job, prompt: tokens, thinking, cached, read: 0, began, reading: 0.0, writing: None, guessed: 0, accepted: 0, before, finished: None }),
            Ok(Err(error)) => {
                if let Err(other) = self.model.give_up() {
                    eprintln!("a conversation could not be saved: {other:#}");
                }
                drop(events.send(Event::Failed(format!("{error:#}"))));
            }
            Err(_) => {
                self.model.reset();
                drop(events.send(Event::Failed("the engine could not process this request".into())));
            }
        }
    }

    fn turn(&mut self, at: usize) {
        let mut running = self.active.remove(at);
        let events = running.job.events.clone();
        let steps = self.model.steps();
        if self.model.is_short(running.seat) {
            let wanted = (self.model.length(running.seat) + ANSWER_ROOM).min(self.model.context());
            self.clear_for(running.seat, wanted);
        }
        let taken = catch_unwind(AssertUnwindSafe(|| -> Result<bool> {
            self.model.sit(running.seat)?;
            if running.writing.is_some() { self.write(&mut running) } else { self.read(&mut running) }
        }));
        let count = |of: fn(&Steps) -> usize| self.model.steps().iter().map(of).sum::<usize>() - steps.iter().map(of).sum::<usize>();
        running.guessed += count(|s| s.guessed);
        running.accepted += count(|s| s.accepted);
        self.clock += 1;
        self.used[running.seat] = self.clock;
        match taken {
            Ok(Ok(true)) => self.active.insert(at, running),
            Ok(Ok(false)) => self.close(running),
            Ok(Err(error)) => {
                if let Err(other) = self.model.give_up() {
                    eprintln!("a conversation could not be saved: {other:#}");
                }
                drop(events.send(Event::Failed(format!("{error:#}"))));
            }
            Err(_) => {
                self.model.reset();
                drop(events.send(Event::Failed("the engine could not process this request".into())));
            }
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
        let others = self.active.iter().map(|r| &r.prompt).chain(self.waiting.iter().map(|w| &w.tokens));
        self.model.forget_pictures(&tokens.iter().chain(others.flatten()).copied().collect::<Vec<_>>());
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

    fn read(&mut self, running: &mut Running) -> Result<bool> {
        if running.job.events.is_closed() {
            return Ok(false);
        }
        let (chunk, grain) = (self.model.chunk(), self.model.grain());
        let fresh = &running.prompt[running.cached..];
        let whole = fresh.len().saturating_sub(1) / grain * grain;
        let stride = match (self.active.iter().any(|r| r.writing.is_some()), self.model.slots()) {
            (true, _) => grain,
            (false, 1) => self.model.stride(),
            (false, _) => (self.model.stride() / 2).max(grain),
        };
        let read = running.read;
        if read > 0 && (read == whole || read.is_multiple_of(MARKED_EVERY * chunk)) {
            self.model.mark();
        }
        let to = if read < whole { (read + stride).min(whole) } else { fresh.len() };
        self.model.expect_more(fresh.len() - to);
        let logits = self.model.feed(&fresh[read..to])?;
        running.read = to;
        if to < fresh.len() {
            return Ok(true);
        }
        self.model.mark();
        running.reading = running.began.elapsed().as_secs_f64();
        self.speeds[0] = fresh.len() as f64 / running.reading;
        let room = self.model.context() - running.prompt.len();
        let mut sampler = Sampler::new(running.job.sampling);
        running.writing = Some(Writing {
            began: Instant::now(),
            ready: VecDeque::from([sampler.pick(&logits)]),
            sampler,
            answer: Answer::new(self.text.clone(), running.job.tools.clone(), running.job.stops.clone(), running.thinking),
            completion: 0,
            longest: running.job.longest.map_or(room, |n| n.min(room)),
        });
        Ok(true)
    }

    fn write(&mut self, running: &mut Running) -> Result<bool> {
        let Running { job, writing: Some(writing), .. } = running else { return Ok(false) };
        let mut reason = None;
        while let Some(token) = writing.ready.pop_front() {
            writing.completion += 1;
            if self.model.config.stops.contains(&token) {
                ensure!(!writing.answer.calling(), "the model stopped inside a tool call");
                reason = Some(if writing.answer.called() { "tool_calls" } else { "stop" });
                break;
            }
            let read = writing.answer.push(token)?;
            let sent = read.parts.into_iter().all(|part| job.events.send(Event::Part(part)).is_ok());
            if read.stopped {
                reason = Some("stop");
                break;
            }
            if !sent || job.events.is_closed() || writing.completion == writing.longest {
                reason = Some("length");
                break;
            }
            if writing.ready.is_empty() {
                let wanted = self.model.length(running.seat) + STEP_ROOM;
                if wanted > self.model.room() {
                    self.clear_for(running.seat, wanted.min(self.model.context()));
                }
                let found = next(&mut self.model, &mut writing.sampler, token, writing.longest - writing.completion)?;
                writing.ready.extend(found);
                return Ok(true);
            }
        }
        let Some(reason) = reason else { return Ok(true) };
        if let Some(part) = writing.answer.finish() {
            drop(job.events.send(Event::Part(part)));
        }
        let (completion, took) = (writing.completion, writing.began.elapsed().as_secs_f64());
        self.speeds[1] = completion as f64 / took;
        running.finished = Some((reason, completion, took));
        Ok(false)
    }

    fn close(&mut self, running: Running) {
        let Some((reason, completion, writing)) = running.finished else { return };
        if let Err(error) = self.learn_profile(&running.before) {
            eprintln!("the expert profile could not be saved: {error:#}");
        }
        self.answered += 1;
        let Running { cached, reading, guessed, accepted, .. } = running;
        let prompt = running.prompt.len();
        println!("done: {prompt} tokens in, {cached} cached, {completion} out, read at {:.0} tok/s in {reading:.2} s, wrote at {:.1} tok/s, {accepted} of {guessed} guesses kept",
            (prompt - cached) as f64 / reading, completion as f64 / writing);
        drop(running.job.events.send(Event::Done { reason, prompt, cached, completion, reading, writing, guessed, accepted }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_goes_back_to_its_own_seat() {
        let folder = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"));
        let options = Options { context: 400, slots: 3, ..Options::default() };
        let (mut engine, _) = Engine::open(folder, &options, Arc::default()).unwrap();
        let talks: [Vec<u32>; 4] = [3, 5, 7, 11].map(|step| (0..60).map(|i| (i * step + step) % 120).collect());
        let more = |talk: &[u32]| [talk, &[9, 9, 9]].concat();
        for (seat, talk) in talks[..2].iter().enumerate() {
            assert_eq!(engine.choose(talk), Some(seat));
            engine.model.sit(seat).unwrap();
            engine.model.feed(talk).unwrap();
            engine.model.mark();
            engine.used[seat] = seat + 1;
        }
        assert_eq!(engine.choose(&more(&talks[1])), Some(1));
        assert_eq!(engine.choose(&more(&talks[0])), Some(0));
        assert_eq!(engine.choose(&talks[2]), Some(2));
        engine.model.sit(2).unwrap();
        engine.model.feed(&talks[2]).unwrap();
        engine.used[2] = 3;
        assert_eq!(engine.choose(&talks[3]), Some(0));
        engine.used[0] = 4;
        assert_eq!(engine.choose(&talks[3]), Some(1));
    }
    #[test]
    fn a_conversation_changed_at_its_start_takes_its_old_seat() {
        let folder = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"));
        let options = Options { context: 1200, slots: 3, ..Options::default() };
        let (mut engine, _) = Engine::open(folder, &options, Arc::default()).unwrap();
        let talk: Vec<u32> = (0..700u32).map(|i| (i * i + i / 7) % 119 + 1).collect();
        engine.choose(&talk);
        engine.model.feed(&talk).unwrap();
        engine.model.mark();
        let changed = [&talk[..9], &[3, 1, 4], &talk[9..], &[5, 6]].concat();
        assert_eq!(engine.choose(&changed), Some(0));
        assert_eq!(engine.replaced, Some((0, 9)));
        let other: Vec<u32> = (0..700u32).map(|i| (i * 13 + i / 5) % 117 + 1).collect();
        assert_eq!(engine.choose(&other), Some(1));
        assert_eq!(engine.replaced, None);
    }
}
