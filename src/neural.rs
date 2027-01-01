use std::fs;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, ensure};
use half::f16;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{MLComputeUnits, MLDictionaryFeatureProvider, MLModel, MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use crate::config::Config;
use crate::gpu::{Buffer, Call, Pass, Shape};
use crate::weights::{Rows, Weights};

pub const ROWS: usize = 1024;
const HALF: usize = 2;
const ALIGNED: usize = 64;
const FLOAT16: u64 = 10;
const INT32: u64 = 23;
const STRING: u64 = 2;
const ARRAY_FLOAT16: u64 = 65552;

#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value > 127 {
            self.0.push(value as u8 | 128);
            value >>= 7;
        }
        self.0.push(value as u8);
    }

    fn number(mut self, field: u64, value: u64) -> Self {
        self.varint(field << 3);
        self.varint(value);
        self
    }

    fn bytes(mut self, field: u64, value: &[u8]) -> Self {
        self.varint(field << 3 | 2);
        self.varint(value.len() as u64);
        self.0.extend_from_slice(value);
        self
    }

    fn text(self, field: u64, value: &str) -> Self {
        self.bytes(field, value.as_bytes())
    }

    fn with(self, field: u64, value: Message) -> Self {
        self.bytes(field, &value.0)
    }

    fn packed(self, field: u64, values: &[usize]) -> Self {
        let mut inner = Message::default();
        values.iter().for_each(|v| inner.varint(*v as u64));
        self.with(field, inner)
    }
}

fn message() -> Message {
    Message::default()
}

fn tensor(kind: u64, shape: &[usize]) -> Message {
    let mut made = message().number(1, kind);
    if !shape.is_empty() {
        made = made.number(2, shape.len() as u64);
    }
    for size in shape {
        made = made.with(3, message().with(1, message().number(1, *size as u64)));
    }
    message().with(1, made)
}

fn named(name: &str, kind: Message) -> Message {
    message().text(1, name).with(2, kind)
}

fn entry(key: &str, value: Message) -> Message {
    message().text(1, key).with(2, value)
}

fn words(value: &str) -> Message {
    message().with(2, tensor(STRING, &[])).with(3, message().with(1, message().with(4, message().text(1, value))))
}

fn feature(name: &str, width: usize) -> Message {
    let array = message().packed(1, &[1, width, 1, ROWS]).number(2, ARRAY_FLOAT16);
    message().text(1, name).with(3, message().with(5, array))
}

struct Graph {
    block: Message,
    weights: Vec<u8>,
    count: u32,
    made: usize,
}

impl Graph {
    fn new() -> Self {
        Self { block: message(), weights: vec![0; ALIGNED], count: 0, made: 0 }
    }

    fn name(&mut self) -> String {
        self.made += 1;
        format!("v{}", self.made)
    }

    fn add(&mut self, operation: Message) {
        self.block = std::mem::take(&mut self.block).with(3, operation);
    }

    fn constant(&mut self, kind: u64, shape: &[usize], value: Message) -> String {
        let name = self.name();
        let value = message().with(2, tensor(kind, shape)).with(3, message().with(1, value));
        self.add(message().text(1, "const").with(3, named(&name, tensor(kind, shape))).with(5, entry("val", value)).with(5, entry("name", words(&name))));
        name
    }

    fn whole(&mut self, shape: &[usize], values: &[usize]) -> String {
        self.constant(INT32, shape, message().with(2, message().packed(1, values)))
    }

    fn apply(&mut self, kind: &str, inputs: &[(&str, &str)], outputs: &[(&str, usize)]) {
        let called = inputs.iter().fold(message().text(1, kind), |all, (key, from)| all.with(2, entry(key, message().with(1, message().text(1, from)))));
        let given = outputs.iter().fold(called, |all, (name, width)| all.with(3, named(name, tensor(FLOAT16, &[1, *width, 1, ROWS]))));
        self.add(given.with(5, entry("name", words(outputs[0].0))));
    }

    fn matrix(&mut self, x: &str, [inputs, outputs]: [usize; 2], values: &[f32], out: &str) {
        let place = self.weights.len();
        self.count += 1;
        self.weights.extend(0xDEADBEEFu32.to_le_bytes());
        self.weights.extend(1u32.to_le_bytes());
        self.weights.extend(((values.len() * HALF) as u64).to_le_bytes());
        self.weights.extend(((place + ALIGNED) as u64).to_le_bytes());
        self.weights.resize(place + ALIGNED, 0);
        values.iter().for_each(|v| self.weights.extend(f16::from_f32(*v).to_le_bytes()));
        self.weights.resize(self.weights.len().next_multiple_of(ALIGNED), 0);
        let shape = [outputs, inputs, 1, 1];
        let weight = self.name();
        let file = message().text(1, "@model_path/weights/weight.bin").number(2, place as u64);
        let value = message().with(2, tensor(FLOAT16, &shape)).with(5, file);
        self.add(message().text(1, "const").with(3, named(&weight, tensor(FLOAT16, &shape))).with(5, entry("val", value)).with(5, entry("name", words(&weight))));
        let kind = self.constant(STRING, &[], message().with(4, message().text(1, "valid")));
        let (strides, pad, dilations, groups) = (self.whole(&[2], &[1, 1]), self.whole(&[4], &[0; 4]), self.whole(&[2], &[1, 1]), self.whole(&[], &[1]));
        self.apply("conv", &[("x", x), ("weight", &weight), ("strides", &strides), ("pad", &pad), ("pad_type", &kind), ("groups", &groups), ("dilations", &dilations)], &[(out, outputs)]);
    }

    fn finish(mut self, inputs: usize, outputs: &[usize]) -> [Vec<u8>; 2] {
        self.weights[..4].copy_from_slice(&self.count.to_le_bytes());
        self.weights[4..8].copy_from_slice(&2u32.to_le_bytes());
        let names: Vec<String> = (0..outputs.len()).map(|i| format!("y{i}")).collect();
        let block = Message(names.iter().fold(message(), |block, name| block.text(2, name)).0.into_iter().chain(self.block.0).collect());
        let function = message().with(1, named("x", tensor(FLOAT16, &[1, inputs, 1, ROWS]))).text(2, "CoreML8").with(3, entry("CoreML8", block));
        let described = names.iter().zip(outputs).fold(message().with(1, feature("x", inputs)), |all, (name, width)| all.with(10, feature(name, *width)));
        [message().number(1, 9).with(2, described).with(502, message().number(1, 1).with(2, entry("main", function))).0, self.weights]
    }
}

fn said(error: Retained<NSError>) -> anyhow::Error {
    anyhow!("{}", error.localizedDescription())
}

fn address(path: &Path) -> Result<Retained<NSURL>> {
    Ok(NSURL::fileURLWithPath(&NSString::from_str(path.to_str().context("the folder's name is not text")?)))
}

struct Plan {
    inputs: usize,
    outputs: Vec<(&'static str, usize)>,
}

fn plans(config: &Config, layer: usize) -> [Plan; 2] {
    let c = config;
    let (wide, before, after) = if c.linear_layers[layer] {
        let wide = c.linear_value_heads * c.linear_value_width;
        let channels = 2 * c.linear_key_heads * c.linear_key_width + wide;
        (wide, vec![("linear_attn.in_proj_qkv", channels), ("linear_attn.in_proj_z", wide)], "linear_attn.out_proj")
    } else {
        let (wide, narrow) = (c.heads * c.head_width, c.key_heads * c.head_width);
        (wide, vec![("self_attn.q_proj", 2 * wide), ("self_attn.k_proj", narrow), ("self_attn.v_proj", narrow)], "self_attn.o_proj")
    };
    [
        Plan { inputs: c.hidden, outputs: before },
        Plan { inputs: wide, outputs: vec![(after, c.hidden)] },
    ]
}

fn file(layer: usize, side: usize) -> String {
    format!("{layer}-{side}.mlmodelc")
}

pub fn build(folder: &Path, out: &Path, mut told: impl FnMut(usize, usize)) -> Result<()> {
    ensure!(!out.exists(), "{} is already there", out.display());
    let config = Config::open(folder)?;
    let weights = Weights::open(folder)?;
    fs::create_dir_all(out)?;
    let layers = config.linear_layers.len();
    let package = out.join("making.mlpackage");
    for layer in 0..layers {
        for (side, plan) in plans(&config, layer).into_iter().enumerate() {
            let read = |name: &str, [inputs, outputs]: [usize; 2]| {
                let rows = Rows::open(&weights, &format!("{}.layers.{layer}.{name}", crate::model::ROOT), inputs)?;
                ensure!(rows.count == outputs, "{name} of layer {layer} has {} rows, not {outputs}", rows.count);
                let mut all = vec![0.0f32; inputs * outputs];
                all.chunks_exact_mut(inputs).enumerate().for_each(|(row, values)| rows.read(&weights, row, 1.0, values));
                Ok::<_, anyhow::Error>(all)
            };
            let mut graph = Graph::new();
            for (i, (name, width)) in plan.outputs.iter().enumerate() {
                let sizes = [plan.inputs, *width];
                graph.matrix("x", sizes, &read(name, sizes)?, &format!("y{i}"));
            }
            let [model, bytes] = graph.finish(plan.inputs, &plan.outputs.iter().map(|(_, width)| *width).collect::<Vec<_>>());
            let inner = package.join("Data/com.apple.CoreML");
            fs::create_dir_all(inner.join("weights"))?;
            fs::write(inner.join("weights/weight.bin"), bytes)?;
            fs::write(inner.join("model.mlmodel"), model)?;
            let item = |name: &str, path: &str| serde_json::json!({"author": "com.apple.CoreML", "description": name, "name": name, "path": format!("com.apple.CoreML/{path}")});
            fs::write(package.join("Manifest.json"), serde_json::json!({
                "fileFormatVersion": "1.0.0", "itemInfoEntries": {"model": item("model.mlmodel", "model.mlmodel"), "weights": item("weights", "weights")}, "rootModelIdentifier": "model",
            }).to_string())?;
            #[allow(deprecated)]
            let made = unsafe { MLModel::compileModelAtURL_error(&*address(&package)?) }.map_err(said).with_context(|| format!("layer {layer} does not compile"))?;
            let made = made.path().context("the compiled model has no path")?.to_string();
            let target = out.join(file(layer, side));
            if fs::rename(&made, &target).is_err() {
                copy(made.as_ref(), &target)?;
                fs::remove_dir_all(&made)?;
            }
            fs::remove_dir_all(&package)?;
        }
        told(layer + 1, layers);
    }
    Ok(())
}

fn copy(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for item in fs::read_dir(from)? {
        let item = item?;
        let target = to.join(item.file_name());
        if item.file_type()?.is_dir() { copy(&item.path(), &target)? } else { fs::copy(item.path(), target).map(drop)? }
    }
    Ok(())
}

struct Plate {
    model: Mutex<Retained<MLModel>>,
    inputs: usize,
    outputs: Vec<usize>,
}

pub struct Plates {
    before: Plate,
    after: Plate,
}

impl Plates {
    pub fn open(folder: &Path, config: &Config, layer: usize) -> Result<Self> {
        let [before, after] = plans(config, layer);
        let open = |side: usize, plan: Plan| {
            let path = folder.join(file(layer, side));
            ensure!(path.exists(), "{} is missing", path.display());
            let model = unsafe {
                let settings = MLModelConfiguration::new();
                settings.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine);
                MLModel::modelWithContentsOfURL_configuration_error(&*address(&path)?, &settings)
            }
            .map_err(said).with_context(|| format!("{} does not open", path.display()))?;
            let plate = Plate { model: Mutex::new(model), inputs: plan.inputs, outputs: plan.outputs.into_iter().map(|(_, width)| width).collect() };
            plate.warm()?;
            Ok::<_, anyhow::Error>(plate)
        };
        Ok(Self { before: open(0, before)?, after: open(1, after)? })
    }

    pub fn before(&self, pass: &mut Pass, x: &Buffer, outputs: &[&Buffer], rows: usize) -> Result<()> {
        self.before.apply(pass, x, outputs, rows, || ())
    }

    pub fn after(&self, pass: &mut Pass, x: &Buffer, y: &Buffer, rows: usize, committed: impl FnOnce()) -> Result<()> {
        self.after.apply(pass, x, &[y], rows, committed)
    }
}

fn array(buffer: &Buffer, width: usize) -> Result<Retained<MLMultiArray>> {
    shaped(buffer.pointer(0, width * ROWS * HALF), width)
}

fn shaped(at: *mut u8, width: usize) -> Result<Retained<MLMultiArray>> {
    let list = |sizes: [usize; 4]| NSArray::from_retained_slice(&sizes.map(|n| NSNumber::new_usize(n)));
    let at = NonNull::new(at.cast()).context("a buffer has no address")?;
    unsafe {
        MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
            MLMultiArray::alloc(), at, &list([1, width, 1, ROWS]), MLMultiArrayDataType::Float16, &list([width * ROWS, ROWS, ROWS, 1]), None)
    }
    .map_err(said)
}

impl Plate {
    fn apply(&self, pass: &mut Pass, x: &Buffer, outputs: &[&Buffer], rows: usize, committed: impl FnOnce()) -> Result<()> {
        ensure!(rows.is_multiple_of(ROWS) && outputs.len() == self.outputs.len(), "the Neural Engine reads {ROWS} tokens at a time");
        let turn = |kernel, from: &Buffer, to: &Buffer, width: usize, pass: &mut Pass| {
            pass.threads(Call { kernel, shape: Shape::default(), buffers: &[from, to], parameters: &[width as u32, ROWS as u32], local: &[] }, [width, rows, 1])
        };
        let given = pass.gpu.scratch("neural_in", rows * self.inputs * HALF)?;
        let made = ["neural_out_0", "neural_out_1", "neural_out_2"].into_iter().zip(&self.outputs)
            .map(|(name, width)| pass.gpu.scratch(name, rows * width * HALF)).collect::<Result<Vec<_>>>()?;
        turn("to_neural", x, &given, self.inputs, pass)?;
        pass.flush(committed)?;
        for at in 0..rows / ROWS {
            let input = array(&given.at(at * ROWS * self.inputs * HALF), self.inputs)?;
            let backings = made.iter().zip(&self.outputs).map(|(b, width)| array(&b.at(at * ROWS * width * HALF), *width)).collect::<Result<Vec<_>>>()?;
            self.predict(&input, &backings)?;
        }
        for ((from, to), width) in made.iter().zip(outputs).zip(&self.outputs) {
            turn("from_neural", from, to, *width, pass)?;
        }
        Ok(())
    }

    fn warm(&self) -> Result<()> {
        let mut blank: Vec<Vec<f16>> = std::iter::once(&self.inputs).chain(&self.outputs).map(|width| vec![f16::ZERO; width * ROWS]).collect();
        let arrays = blank.iter_mut().zip(std::iter::once(&self.inputs).chain(&self.outputs))
            .map(|(values, width)| shaped(values.as_mut_ptr().cast(), *width)).collect::<Result<Vec<_>>>()?;
        self.predict(&arrays[0], &arrays[1..])
    }

    fn predict(&self, input: &MLMultiArray, outputs: &[Retained<MLMultiArray>]) -> Result<()> {
        let names: Vec<_> = (0..outputs.len()).map(|i| NSString::from_str(&format!("y{i}"))).collect();
        let keys: Vec<&NSString> = names.iter().map(|n| &**n).collect();
        let values: Vec<&AnyObject> = outputs.iter().map(|o| -> &AnyObject { o }).collect();
        unsafe {
            let given = NSDictionary::from_slices(&[&*NSString::from_str("x")], &[input as &AnyObject]);
            let features = MLDictionaryFeatureProvider::initWithDictionary_error(MLDictionaryFeatureProvider::alloc(), &given).map_err(said)?;
            let options = MLPredictionOptions::new();
            options.setOutputBackings(&NSDictionary::from_slices(&keys, &values));
            let model = self.model.lock().unwrap_or_else(|e| e.into_inner());
            let found = model.predictionFromFeatures_options_error(ProtocolObject::from_ref(&*features), &options).map_err(said).context("the Neural Engine stopped")?;
            for (name, backing) in names.iter().zip(outputs) {
                use objc2_core_ml::MLFeatureProvider;
                let used = found.featureValueForName(name).and_then(|v| v.multiArrayValue()).context("the Neural Engine gave no answer")?;
                ensure!(std::ptr::eq(&*used, &**backing), "the Neural Engine did not use the buffer it was given");
            }
        }
        Ok(())
    }
}
