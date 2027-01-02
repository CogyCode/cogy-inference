use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Context, Result, anyhow, ensure};
use minijinja::value::Serde;
use minijinja::{Environment, Error, ErrorKind, Value as Shown};
use serde_json::{Map, Value, json};
use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions, Tokenizer};

use crate::tools::open_arguments;

const MARK: u32 = 0xF0000;
const MARKS: u32 = 0xFFFE;
const THINK: &str = "<think>";
const THOUGHT: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

pub struct Text {
    tokenizer: Tokenizer,
    template: Environment<'static>,
    controls: Vec<(String, u32)>,
    finder: AhoCorasick,
    pub thought: u32,
    pub call_open: u32,
    pub call_close: u32,
}

impl Text {
    pub fn message_of(&self, tokens: &[u32]) -> Option<usize> {
        let start = self.controls.iter().find(|(name, _)| name == "<|im_start|>")?.1;
        tokens.iter().filter(|token| **token == start).count().checked_sub(1)
    }
}

pub fn pictures(messages: &[Value]) -> Result<Vec<&str>> {
    let mut found = Vec::new();
    for part in messages.iter().filter_map(|m| m["content"].as_array()).flatten() {
        if !matches!(part["type"].as_str(), Some("image_url" | "image")) {
            continue;
        }
        let image = &part["image_url"];
        ensure!(image["detail"].is_null() || image["detail"] == "auto", "an image's detail can only be auto");
        found.push(image["url"].as_str().or(image.as_str()).context("an image has no image_url.url")?);
    }
    Ok(found)
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    pub thinking: bool,
}

impl Text {
    pub fn open(folder: &Path) -> Result<Self> {
        let nested = folder.join("tokenizer-compat/tokenizer.json");
        let path = if nested.is_file() { nested } else { folder.join("tokenizer.json") };
        let tokenizer = tokenizers::from_file(&path).map_err(|e| anyhow!("{} cannot be used: {e}", path.display()))?;
        let mut controls: Vec<(String, u32)> = tokenizer.get_added_vocabulary().get_added_tokens_decoder()
            .filter(|(_, token)| token.special)
            .map(|(id, token)| (token.content, id))
            .collect();
        controls.sort_by_key(|c| std::cmp::Reverse(c.0.len()));
        ensure!(controls.len() < MARKS as usize, "the tokenizer has too many control tokens");
        let control = |name: &str| tokenizer.token_to_id(name).with_context(|| format!("the tokenizer has no {name}"));
        let (thought, call_open, call_close) = (control(THOUGHT)?, control(CALL_OPEN)?, control(CALL_CLOSE)?);
        let finder = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(controls.iter().map(|(control, _)| control))?;
        let path = folder.join("chat_template.jinja");
        let source = std::fs::read_to_string(&path)
            .with_context(|| format!("{} cannot be read", path.display()))?
            .replace("{%- generation -%}", "{%- if true -%}")
            .replace("{%- endgeneration -%}", "{%- endif -%}");
        let mut template = Environment::new();
        template.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        template.add_function("raise_exception", |message: String| -> Result<Shown, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        template.add_filter("tojson", |value: Shown| -> Result<String, Error> {
            let value = serde_json::to_value(&value).map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))?;
            let mut out = String::new();
            write_json(&value, &mut out);
            Ok(out)
        });
        template.add_template_owned("chat", source).with_context(|| format!("{} cannot be used", path.display()))?;
        Ok(Self { tokenizer, template, controls, finder, thought, call_open, call_close })
    }

    fn guard(&self, value: &mut Value) {
        match value {
            Value::String(text) => {
                for (i, (control, _)) in self.controls.iter().enumerate() {
                    if text.contains(control.as_str()) {
                        *text = text.replace(control.as_str(), &mark(i).to_string());
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| self.guard(item)),
            Value::Object(fields) => {
                *fields = std::mem::take(fields).into_iter()
                    .map(|(name, mut field)| {
                        let mut name = Value::String(name);
                        self.guard(&mut name);
                        self.guard(&mut field);
                        (name.as_str().unwrap_or_default().to_string(), field)
                    })
                    .collect();
            }
            _ => {}
        }
    }

    fn encode(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let mut whole = String::with_capacity(text.len());
        for c in text.chars() {
            match (c as u32).checked_sub(MARK).and_then(|i| self.controls.get(i as usize)) {
                Some((control, _)) => whole.push_str(control),
                None => whole.push(c),
            }
        }
        let options = EncodeOptions::no_specials().with_encode_special_tokens(true);
        let found = self.tokenizer.encode(whole.as_str(), &options).wait().map_err(|e| anyhow!("the text cannot be encoded: {e}"))?;
        out.extend(found.iter().flat_map(|e| e.ids().iter().copied()));
        Ok(())
    }

    pub fn encode_controls(&self, text: &str) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        let mut from = 0;
        for found in self.finder.find_iter(text) {
            self.encode(&text[from..found.start()], &mut tokens)?;
            tokens.push(self.controls[found.pattern()].1);
            from = found.end();
        }
        self.encode(&text[from..], &mut tokens)?;
        Ok(tokens)
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer.decode(tokens, &DecodeOptions::default()).map_err(|e| anyhow!("the answer cannot be decoded: {e}"))
    }

    pub fn prompt(&self, messages: &[Value], tools: &[Value], settings: &Map<String, Value>) -> Result<Prompt> {
        let mut messages = messages.to_vec();
        open_arguments(&mut messages)?;
        let mut content = json!({"messages": messages, "tools": tools});
        self.guard(&mut content);
        let mut given = Value::Object(settings.clone());
        self.guard(&mut given);
        let mut given = given.as_object().cloned().unwrap_or_default();
        given.extend(content.as_object().cloned().unwrap_or_default());
        given.insert("add_generation_prompt".into(), true.into());
        let shown = self.template.get_template("chat")?.render(Serde(&given))
            .map_err(|e| anyhow!("{}", e.detail().map_or_else(|| e.to_string(), str::to_string)))?;
        let tokens = self.encode_controls(&shown)?;
        Ok(Prompt { tokens, thinking: shown.trim_end().ends_with(THINK) })
    }

    pub fn stream(&self) -> DecodeStream {
        self.tokenizer.decode_stream(Vec::new(), DecodeOptions::default())
    }
}

fn mark(index: usize) -> char {
    char::from_u32(MARK + index as u32).expect("marks stay inside a private plane")
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            out.push('{');
            for (i, (name, field)) in fields.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                out.push_str(&Value::from(name.as_str()).to_string());
                out.push_str(": ");
                write_json(field, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}
