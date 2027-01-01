use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

pub fn check(tools: &[Value]) -> Result<()> {
    for tool in tools {
        ensure!(tool.get("type").is_none_or(|t| t == "function"), "only function tools are supported");
        ensure!(function(tool)["name"].as_str().is_some_and(|n| !n.is_empty()), "a tool has no function name");
    }
    Ok(())
}

fn is_text(tools: &[Value], name: &str, key: &str) -> bool {
    let Some(tool) = tools.iter().map(function).find(|f| f["name"] == name) else { return false };
    tool["parameters"]["properties"][key]["type"] == "string"
}

pub fn read(body: &str, tools: &[Value]) -> Result<ToolCall> {
    let unreadable = || format!("the model wrote a tool call that cannot be read: {body}");
    let inner = body.trim().strip_prefix("<function=").and_then(|b| b.strip_suffix("</function>")).with_context(unreadable)?;
    let (name, mut rest) = inner.split_once('>').with_context(unreadable)?;
    let mut arguments = Map::new();
    while let Some(next) = Some(rest.trim_start()).filter(|r| !r.is_empty()) {
        let (key, value) = next.strip_prefix("<parameter=").and_then(|n| n.split_once('>')).with_context(unreadable)?;
        let end = value.match_indices("</parameter>").map(|(at, _)| at)
            .find(|at| {
                let after = value[at + "</parameter>".len()..].trim_start();
                after.is_empty() || after.starts_with("<parameter=")
            })
            .with_context(unreadable)?;
        rest = &value[end + "</parameter>".len()..];
        let value = &value[..end];
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let read = if is_text(tools, name, key) { None } else { serde_json::from_str(value).ok() };
        arguments.insert(key.to_string(), read.unwrap_or_else(|| value.into()));
    }
    Ok(ToolCall { name: name.to_string(), arguments })
}

pub fn open_arguments(messages: &mut [Value]) -> Result<()> {
    for message in messages {
        let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else { continue };
        for call in calls {
            let Some(arguments) = call.get_mut("function").and_then(|f| f.get_mut("arguments")) else { continue };
            if let Some(text) = arguments.as_str() {
                let read: Map<String, Value> = if text.trim().is_empty() { Map::new() } else {
                    serde_json::from_str(text).with_context(|| format!("a tool call's arguments are not a JSON object: {text}"))?
                };
                *arguments = read.into();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![json!({"type": "function", "function": {"name": "edit", "parameters": {"properties": {
            "path": {"type": "string"}, "line": {"type": "integer"}, "text": {"type": "string"}}}}})]
    }

    #[test]
    fn values_follow_the_schema() {
        let call = read("\n<function=edit>\n<parameter=path>\n42\n</parameter>\n<parameter=line>\n7\n</parameter>\n<parameter=text>\na\n\n</parameter>\n</function>\n", &tools()).unwrap();
        assert_eq!(call.name, "edit");
        assert_eq!(Value::from(call.arguments), json!({"path": "42", "line": 7, "text": "a\n"}));
    }

    #[test]
    fn a_value_may_hold_markup() {
        let call = read("<function=edit>\n<parameter=text>\nuse </parameter> here\n</function>\n</parameter>\n</function>", &tools()).unwrap();
        assert_eq!(call.arguments["text"], "use </parameter> here\n</function>");
    }

    #[test]
    fn no_arguments_is_a_call() {
        assert!(read("<function=edit>\n</function>", &[]).unwrap().arguments.is_empty());
    }

    #[test]
    fn broken_markup_is_an_error() {
        for body in ["", "<function=edit>", "<function=edit>\n<parameter=a>\n1\n</function>", "{\"name\": \"edit\"}"] {
            assert!(read(body, &[]).is_err(), "{body}");
        }
    }

    #[test]
    fn written_arguments_become_objects() {
        let mut messages = vec![json!({"role": "assistant", "tool_calls": [{"function": {"name": "a", "arguments": "{\"z\": 1, \"b\": 2}"}}]})];
        open_arguments(&mut messages).unwrap();
        assert_eq!(messages[0]["tool_calls"][0]["function"]["arguments"].to_string(), "{\"z\":1,\"b\":2}");
        let mut messages = vec![json!({"tool_calls": [{"function": {"arguments": "[1]"}}]})];
        assert!(open_arguments(&mut messages).is_err());
    }
}
