use anyhow::{Result, anyhow};
use serde_json::Value;
use tokenizers::DecodeStream;

use crate::text::Text;
use crate::tools::{self, ToolCall};

#[derive(Debug, PartialEq)]
pub enum Part {
    Reasoning(String),
    Content(String),
    Tool(ToolCall),
}

enum Mode {
    Thinking,
    Writing,
    Calling(Vec<u32>),
}

pub struct Answer<'a> {
    text: &'a Text,
    tools: &'a [Value],
    stream: DecodeStream,
    stops: Stops<'a>,
    mode: Mode,
    called: bool,
}

pub struct Read {
    pub parts: Vec<Part>,
    pub stopped: bool,
}

impl<'a> Answer<'a> {
    pub fn new(text: &'a Text, tools: &'a [Value], stops: &'a [String], thinking: bool) -> Self {
        let mode = if thinking { Mode::Thinking } else { Mode::Writing };
        Self { text, tools, stream: text.stream(), stops: Stops::new(stops), mode, called: false }
    }

    pub fn called(&self) -> bool {
        self.called
    }

    fn step(&mut self, token: u32) -> Result<String> {
        let piece = self.stream.step(&[token]).map_err(|e| anyhow!("the answer cannot be decoded: {e}"))?;
        Ok(piece.unwrap_or_default())
    }

    pub fn push(&mut self, token: u32) -> Result<Read> {
        let mut parts = Vec::new();
        let mut stopped = false;
        match &mut self.mode {
            Mode::Thinking if token == self.text.thought => {
                self.mode = Mode::Writing;
                self.stream = self.text.stream();
            }
            Mode::Thinking => parts.extend(Some(self.step(token)?).filter(|p| !p.is_empty()).map(Part::Reasoning)),
            Mode::Writing if token == self.text.call_open && !self.tools.is_empty() => {
                parts.extend(Some(self.stops.rest()).filter(|p| !p.is_empty()).map(Part::Content));
                self.mode = Mode::Calling(Vec::new());
            }
            Mode::Writing => {
                let piece = self.step(token)?;
                let (shown, found) = self.stops.push(&piece);
                stopped = found;
                let blank = self.called && shown.trim().is_empty();
                parts.extend(Some(shown).filter(|p| !p.is_empty() && !blank).map(Part::Content));
            }
            Mode::Calling(body) if token == self.text.call_close => {
                let call = tools::read(&self.text.decode(body)?, self.tools)?;
                parts.push(Part::Tool(call));
                self.called = true;
                self.mode = Mode::Writing;
                self.stream = self.text.stream();
            }
            Mode::Calling(body) => body.push(token),
        }
        Ok(Read { parts, stopped })
    }

    pub fn finish(mut self) -> Option<Part> {
        Some(self.stops.rest()).filter(|p| !p.is_empty()).map(Part::Content)
    }

    pub fn calling(&self) -> bool {
        matches!(self.mode, Mode::Calling(_))
    }
}

struct Stops<'a> {
    stops: &'a [String],
    held: String,
}

impl<'a> Stops<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self { stops, held: String::new() }
    }

    fn push(&mut self, piece: &str) -> (String, bool) {
        self.held.push_str(piece);
        if let Some(at) = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min() {
            let shown = self.held[..at].to_string();
            self.held.clear();
            return (shown, true);
        }
        let keep = self.held.char_indices().map(|(at, _)| at)
            .find(|at| self.stops.iter().any(|stop| stop.starts_with(&self.held[*at..])))
            .unwrap_or(self.held.len());
        (self.held.drain(..keep).collect(), false)
    }

    fn rest(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_split_over_pieces_is_found_and_never_shown() {
        let stops = ["END".to_string()];
        let mut found = Stops::new(&stops);
        assert_eq!(found.push("one E"), ("one ".into(), false));
        assert_eq!(found.push("N"), ("".into(), false));
        assert_eq!(found.push("D two"), ("".into(), true));
        assert_eq!(found.rest(), "");
    }

    #[test]
    fn text_that_only_looks_like_a_stop_is_shown() {
        let stops = ["END".to_string()];
        let mut found = Stops::new(&stops);
        assert_eq!(found.push("EN"), ("".into(), false));
        assert_eq!(found.push("TER E"), ("ENTER ".into(), false));
        assert_eq!(found.rest(), "E");
    }

    fn text() -> Text {
        Text::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny").as_ref()).unwrap()
    }

    fn run(text: &Text, tools: &[Value], written: &str, thinking: bool) -> Result<(Vec<Part>, bool)> {
        let mut answer = Answer::new(text, tools, &[], thinking);
        let mut parts = Vec::new();
        for token in text.encode_controls(written)? {
            parts.extend(answer.push(token)?.parts);
        }
        let called = answer.called();
        parts.extend(answer.finish());
        let mut joined: Vec<Part> = Vec::new();
        for part in parts {
            match (joined.last_mut(), part) {
                (Some(Part::Content(a)), Part::Content(b)) | (Some(Part::Reasoning(a)), Part::Reasoning(b)) => a.push_str(&b),
                (_, part) => joined.push(part),
            }
        }
        Ok((joined, called))
    }

    #[test]
    fn thinking_text_and_calls_are_told_apart() {
        let text = text();
        let tools = [serde_json::json!({"function": {"name": "ls"}})];
        let call = "<tool_call>\n<function=ls>\n<parameter=depth>\n2\n</parameter>\n</function>\n</tool_call>";
        let (parts, called) = run(&text, &tools, &format!("plan</think>Looking{call}\n{call}"), true).unwrap();
        let made = ToolCall { name: "ls".into(), arguments: serde_json::from_str("{\"depth\": 2}").unwrap() };
        assert!(called);
        assert_eq!(parts, [Part::Reasoning("plan".into()), Part::Content("Looking".into()), Part::Tool(made.clone()), Part::Tool(made)]);
    }

    #[test]
    fn a_broken_call_is_an_error() {
        let tools = [serde_json::json!({"function": {"name": "ls"}})];
        assert!(run(&text(), &tools, "<tool_call>oops</tool_call>", false).is_err());
    }
}
