import {pipeline,env} from '@huggingface/transformers';
env.allowLocalModels=false;
env.backends.onnx.wasm.numThreads=1;
let transcriber;
self.onmessage=async({data})=>{try{
 if(!transcriber){transcriber=await pipeline('automatic-speech-recognition','onnx-community/whisper-tiny',{device:'wasm',dtype:'q8',progress_callback:p=>self.postMessage({type:'progress',file:p.file,status:p.status,progress:p.progress,loaded:p.loaded,total:p.total})});}
 if(data.type==='load'){self.postMessage({type:'ready'});return;}
 const options={task:'transcribe',return_timestamps:true,chunk_length_s:30,stride_length_s:5,callback_function:()=>self.postMessage({type:'working'})};
 if(data.language!=='auto')options.language=data.language;
 const output=await transcriber(data.audio,options);
 self.postMessage({type:'result',output});
 }catch(e){self.postMessage({type:'error',message:e.message||String(e)});}
};
