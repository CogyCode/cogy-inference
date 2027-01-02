use std::collections::HashMap;
use std::net::IpAddr;

use anyhow::{Context, Result, bail, ensure};
use cogy_inference::convert::convert;
use cogy_inference::generate::Worker;
use cogy_inference::model::{Options, Sessions};
use cogy_inference::neural;
use cogy_inference::pack::{Bits, pack};
use cogy_inference::serve::{Service, router};
use tokio::signal::unix::{SignalKind, signal};

const USAGE: &str = "\n  cogy-inference serve --model <folder> --name <name> --context <tokens> --host <address> --port <port> [--expert-memory <GB>] [--packed <file>] [--draft <folder>]\n      [--sessions <folder> --session-space <GB>] [--profiles <folder>] [--neural <folder>] [--loop <folder>] [--slots <number>] [--memory <GB>]\n  cogy-inference neural --model <folder> --out <folder>\n  cogy-inference convert --original <folder> --expert-bits <2 to 8> --other-bits <2 to 8> --out <folder>\n  cogy-inference pack --model <folder> [--original <folder>] --expert-bits <2 to 4> [--other-bits <2 to 8>] --out <file>";

const SERVE_HELP: &str = "\
  --model <folder>         Folder of the model
  --name <name>            Name the model is served as
  --context <tokens>       Longest conversation
  --host <address>         Address to listen on
  --port <port>            Port to listen on
  --expert-memory <GB>     RAM for experts, the rest read from the SSD
  --packed <file>          Smaller weights made by pack
  --draft <folder>         DFlash2 draft model
  --sessions <folder>      Folder that keeps conversations
  --session-space <GB>     SSD space for conversations
  --profiles <folder>      Folder that keeps which experts each kind of job uses
  --neural <folder>        Neural Engine files made by neural
  --loop <folder>          Looped Qwen4 adapter, which runs the middle layers 2 or 3 times
  --slots <number>         Conversations answered side by side, 1 to 16
  --memory <GB>            Most memory for weights and conversations, 70% of the Mac's when not given
";

fn main() -> Result<()> {
    let mut given = std::env::args().skip(1);
    match given.next().as_deref() {
        Some("--help") => {
            println!("usage: {USAGE}\n\nserve takes:");
            print!("{SERVE_HELP}");
            Ok(())
        }
        Some("serve") if std::env::args().any(|a| a == "--help") => {
            print!("{SERVE_HELP}");
            Ok(())
        }
        Some("serve") => serve(options(given, &["--model", "--name", "--context", "--host", "--port", "--expert-memory", "--packed", "--draft", "--sessions", "--session-space", "--profiles", "--neural", "--loop", "--slots", "--memory"])?),
        Some("convert") => {
            let mut options = options(given, &["--original", "--expert-bits", "--other-bits", "--out"])?;
            let experts = take(&mut options, "--expert-bits")?.parse().context("--expert-bits is not a number")?;
            let others = Some(take(&mut options, "--other-bits")?.parse().context("--other-bits is not a number")?);
            let (original, out) = (take(&mut options, "--original")?, take(&mut options, "--out")?);
            convert(original.as_ref(), out.as_ref(), Bits { experts, others }, |done, all| eprint!("\r{}%", done * 100 / all))?;
            eprintln!("\r{out} is ready");
            Ok(())
        }
        Some("neural") => {
            let mut options = options(given, &["--model", "--out"])?;
            let (model, out) = (take(&mut options, "--model")?, take(&mut options, "--out")?);
            neural::build(model.as_ref(), out.as_ref(), |done, all| eprint!("\r{done} of {all}"))?;
            eprintln!("\r{out} is ready");
            Ok(())
        }
        Some("pack") => {
            let mut options = options(given, &["--model", "--original", "--expert-bits", "--other-bits", "--out"])?;
            let experts = take(&mut options, "--expert-bits")?.parse().context("--expert-bits is not a number")?;
            let original = options.remove("--original");
            let others = options.remove("--other-bits").map(|b| b.parse().context("--other-bits is not a number")).transpose()?;
            let (model, out) = (take(&mut options, "--model")?, take(&mut options, "--out")?);
            pack(model.as_ref(), original.as_deref().map(AsRef::as_ref), out.as_ref(), Bits { experts, others }, |done, all| eprint!("\r{}%", done * 100 / all))?;
            eprintln!("\r{out} is ready");
            Ok(())
        }
        Some("--version") => {
            println!("{}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => bail!("usage: {USAGE}"),
    }
}

fn options(mut given: impl Iterator<Item = String>, known: &[&str]) -> Result<HashMap<String, String>> {
    let mut options = HashMap::new();
    while let Some(option) = given.next() {
        ensure!(known.contains(&option.as_str()), "{option} is not an option\nusage: {USAGE}");
        let value = given.next().with_context(|| format!("{option} has no value"))?;
        ensure!(options.insert(option.clone(), value).is_none(), "{option} is given twice");
    }
    Ok(options)
}

fn take(options: &mut HashMap<String, String>, name: &str) -> Result<String> {
    options.remove(name).with_context(|| format!("{name} is missing\nusage: {USAGE}"))
}

fn serve(mut options: HashMap<String, String>) -> Result<()> {
    let mut size = |name: &str| {
        options.remove(name)
            .map(|gb| gb.parse::<f64>().ok().filter(|gb| *gb > 0.0 && gb.is_finite()).map(|gb| (gb * 1e9) as usize).with_context(|| format!("{name} is not a number of GB")))
            .transpose()
    };
    let (expert_memory, space, memory) = (size("--expert-memory")?, size("--session-space")?, size("--memory")?);
    let sessions = match (options.remove("--sessions"), space) {
        (Some(folder), Some(space)) => Some(Sessions { folder: folder.into(), space: space as u64 }),
        (None, None) => None,
        _ => bail!("--sessions and --session-space go together"),
    };
    let experts = options.remove("--packed").map(Into::into);
    let profiles = options.remove("--profiles").map(Into::into);
    let draft = options.remove("--draft").map(Into::into);
    let neural = options.remove("--neural").map(Into::into);
    let loops = options.remove("--loop").map(Into::into);
    let slots = options.remove("--slots").map_or(Ok(1), |n| n.parse().context("--slots is not a number"))?;
    let mut take = |name: &str| take(&mut options, name);
    let (model, name) = (take("--model")?, take("--name")?);
    let context = take("--context")?.parse().context("--context is not a number of tokens")?;
    let host: IpAddr = take("--host")?.parse().context("--host is not an address")?;
    let port: u16 = take("--port")?.parse().context("--port is not a port")?;
    let worker = Worker::start(model.into(), Options { context, expert_memory, experts, draft, sessions, profiles, neural, loops, slots, memory })?;
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind((host, port)).await.with_context(|| format!("{host}:{port} cannot be used"))?;
        println!("{name} is ready at http://{}", listener.local_addr()?);
        let stopper = worker.stopper();
        let mut ended = signal(SignalKind::terminate())?;
        tokio::select! {
            served = axum::serve(listener, router(Service { name, worker, local: host.is_loopback() })) => served?,
            _ = ended.recv() => tokio::task::spawn_blocking(move || stopper.stop()).await??,
        }
        Ok(())
    })
}
