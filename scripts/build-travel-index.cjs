// Run from the project root with @huggingface/transformers@3.5.2 installed
// under node_modules/.clip-tools and the pinned model files under node_modules/.travel-model.
const fs = require("node:fs");
const {AutoTokenizer,env} = require("../node_modules/.clip-tools/node_modules/@huggingface/transformers/dist/transformers.node.cjs");
const ort = require("../node_modules/.clip-tools/node_modules/onnxruntime-node");
const descriptions = {
    Architecture:"architecture, buildings, a bridge, a tower or a temple",
    Beaches:"a sandy beach on the coast with sand and surf",
    Ocean:"ocean waves, the blue sea and the horizon",
    Mountains:"a mountain landscape with peaks and hills",
    "Lakes & Rivers":"a lake or river surrounded by land",
    Forests:"forest, trees and woodland",
    Flowers:"flowers in bloom",
    Animals:"an animal, fish, pet or wild bird",
    Food:"food, a meal, dessert or a drink",
    Activities:"people doing sports or outdoor activities",
    "City Life":"a busy city street, urban skyline or downtown",
    People:"a portrait of a person, friends or a family",
    "Sunrise & Sunset":"a sunrise or sunset with a glowing orange sky",
    "Night Sky":"the moon, stars or the milky way at night",
    "Art & Culture":"a museum, sculpture, painting or cultural festival",
    Other:"an ordinary object or indoor room"
};
async function main() {
    env.allowRemoteModels = false;
    env.localModelPath = "node_modules/";
    const tokenizer = await AutoTokenizer.from_pretrained(require("node:path").resolve("node_modules/.travel-model"));
    const model = await ort.InferenceSession.create("node_modules/.travel-model/onnx/text_model_quantized.onnx");
    const landmarks = fs.readFileSync("scripts/travel-landmarks.txt","utf8").trim().split(/\r?\n/).map(line=>line.split("|"));
    const prompts = [...Object.values(descriptions),"an ordinary building, house or street with no famous landmark",
        ...landmarks.map(([name,city,country])=>name+" in "+city+", "+country)];
    const vectors = [];
    for (let i=0;i<prompts.length;i+=8) {
        const {input_ids} = tokenizer(prompts.slice(i,i+8).map(t=>"a photo of "+t+"."),{padding:true});
        const {text_embeds:v} = await model.run({input_ids:new ort.Tensor("int64",input_ids.data,input_ids.dims)});
        for (let j=0;j<v.dims[0];j++) {
            const values = v.data.slice(j*512,(j+1)*512);
            const norm = Math.hypot(...values);
            vectors.push(Array.from(values,x=>Math.round(x/norm*10000)));
        }
    }
    fs.writeFileSync("model/visualIndex.json",JSON.stringify({labels:Object.keys(descriptions),landmarks,vectors}));
    console.log(landmarks.length,"landmarks,",vectors.length,"vectors");
}
main().catch(e=>{console.error(e);process.exitCode=1;});
