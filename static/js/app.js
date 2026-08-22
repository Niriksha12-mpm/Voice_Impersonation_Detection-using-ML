document.addEventListener('DOMContentLoaded', ()=>{
  const analyzeBtn = document.getElementById('analyzeBtn');
  const recordBtn = document.getElementById('recordBtn');
  const fileInput = document.getElementById('fileInput');
  const audioPlayer = document.getElementById('audioPlayer');
  analyzeBtn.addEventListener('click', doAnalyze);
  fileInput.addEventListener('change', ()=>{ const f = fileInput.files[0]; if(f){ handleSelectedFile(f); } });
  if(recordBtn){
    recordBtn.addEventListener('click', toggleRecording);
  }
  // feature support checks
  const autoTrimCheckbox = document.getElementById('autoTrim');
  if(!window.MediaRecorder || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
    if(recordBtn){ recordBtn.disabled = true; recordBtn.title = 'Recording not supported in this browser'; }
  }
});

async function doAnalyze(){
  const form = document.getElementById('uploadForm');
  const fileInput = document.getElementById('fileInput');
  if(!fileInput.files || fileInput.files.length===0){
    alert('Please select an audio file first');
    return;
  }
  const fd = new FormData();
  fd.append('file', fileInput.files[0]);
  fd.append('model', document.getElementById('modelSelect').value);

  // UI
  document.getElementById('noResult').classList.add('d-none');
  document.getElementById('resultContent').classList.add('d-none');
  document.getElementById('loading').classList.remove('d-none');

  try{
    const res = await fetch('/predict', {method:'POST', body: fd});
    const j = await res.json();
    showResult(j);
  }catch(err){
    alert('Prediction failed: '+err);
  }finally{
    document.getElementById('loading').classList.add('d-none');
  }
}

// Recording support
let mediaRecorder = null;
let recordedChunks = [];
let recordingStart = 0;
let timerInterval = null;

async function toggleRecording(){
  if(!mediaRecorder || mediaRecorder.state==='inactive'){
    await startRecording();
  } else {
    stopRecording();
  }
}

async function startRecording(){
  const recordBtn = document.getElementById('recordBtn');
  const timer = document.getElementById('recordTimer');
  try{
    const stream = await navigator.mediaDevices.getUserMedia({audio:true});
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e=>{ if(e.data && e.data.size>0) recordedChunks.push(e.data); };
    mediaRecorder.onstop = ()=>{ finalizeRecording(); };
    mediaRecorder.start();
    recordingStart = Date.now();
    timerInterval = setInterval(()=>{
      const s = Math.floor((Date.now()-recordingStart)/1000);
      timer.textContent = `Recording — ${s}s`;
    }, 300);
    if(recordBtn){ recordBtn.textContent='Stop'; recordBtn.classList.add('btn-danger'); recordBtn.classList.remove('btn-outline-danger'); }
  }catch(err){
    alert('Microphone access denied or not available: '+err.message);
  }
}

function stopRecording(){
  if(!mediaRecorder) return;
  mediaRecorder.stop();
  if(timerInterval) clearInterval(timerInterval);
  const recordBtn = document.getElementById('recordBtn');
  const timer = document.getElementById('recordTimer');
  timer.textContent = 'Recording stopped';
  if(recordBtn){ recordBtn.textContent='Record'; recordBtn.classList.remove('btn-danger'); recordBtn.classList.add('btn-outline-danger'); }
}

function finalizeRecording(){
  const blob = new Blob(recordedChunks, {type: recordedChunks[0]?.type || 'audio/webm'});
  const audioPlayer = document.getElementById('audioPlayer');
  audioPlayer.src = URL.createObjectURL(blob);
  const fileName = `recording_${Date.now()}.webm`;
  try{
    const file = new File([blob], fileName, {type: blob.type});
    // set to file input via DataTransfer
    const dt = new DataTransfer();
    dt.items.add(file);
    const fileInput = document.getElementById('fileInput');
    fileInput.files = dt.files;
    document.getElementById('audioInfo').textContent = `${file.name} — ${(file.size/1024|0)} KB (recorded)`;
    // process selection (draw waveform + optional trim)
    handleSelectedFile(file);
  }catch(err){
    // Fallback: store blob on window for manual upload
    window.__lastRecordedBlob = blob;
    document.getElementById('audioInfo').textContent = `Recording ready — ${Math.round(blob.size/1024)} KB`;
  }
}

// --- waveform + trimming utilities ---
const _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
let _lastAudioBuffer = null;
let _selection = null; // {startSample, endSample}
async function handleSelectedFile(file){
  const arrayBuffer = await file.arrayBuffer();
  let audioBuffer;
  try{ audioBuffer = await _audioCtx.decodeAudioData(arrayBuffer.slice(0)); }
  catch(e){
    // some browsers need offline decoding fallback
    audioBuffer = await decodeAudioOffline(arrayBuffer);
  }
  _lastAudioBuffer = audioBuffer;
  // draw waveform
  drawWaveform(audioBuffer);
  // update player to play decoded buffer (preserve original mime)
  const audioPlayer = document.getElementById('audioPlayer');
  audioPlayer.src = URL.createObjectURL(file);
  document.getElementById('audioInfo').textContent = `${file.name} — ${(file.size/1024|0)} KB`;
  // auto-trim if enabled
  const autoTrim = document.getElementById('autoTrim')?.checked;
  if(autoTrim){
    const thresh = parseFloat(document.getElementById('thresholdRange')?.value || 0.01);
    const pad = parseFloat(document.getElementById('paddingInput')?.value || 0.05);
    const trimmed = trimSilence(audioBuffer, thresh, pad);
    const wavBlob = audioBufferToWavBlob(trimmed);
    const fname = (file.name||'trimmed') .replace(/\.[^.]*$/,'') + '_trimmed.wav';
    setFileInputFromBlob(wavBlob, fname);
    document.getElementById('audioInfo').textContent += ' — trimmed';
  }
}

function decodeAudioOffline(arrayBuffer){
  return new Promise((resolve, reject)=>{
    const offlineCtx = new OfflineAudioContext(1, 1, 44100);
    offlineCtx.startRendering().then(()=> reject(new Error('offline decode failed'))).catch(reject);
  });
}

function drawWaveform(audioBuffer){
  const canvas = document.getElementById('waveformCanvas');
  if(!canvas) return;
  const ch = audioBuffer.numberOfChannels>0? audioBuffer.getChannelData(0) : new Float32Array(0);
  const width = canvas.width = canvas.clientWidth * (window.devicePixelRatio||1);
  const height = canvas.height = canvas.clientHeight * (window.devicePixelRatio||1);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,width,height);
  ctx.fillStyle = '#f8f9fa'; ctx.fillRect(0,0,width,height);
  ctx.lineWidth = 1 * (window.devicePixelRatio||1);
  ctx.strokeStyle = '#0d6efd';
  const step = Math.ceil(ch.length / width);
  ctx.beginPath();
  const mid = height/2;
  for(let i=0;i<width;i++){
    let min=1, max=-1;
    const start = i*step;
    for(let j=0;j<step && (start+j)<ch.length;j++){
      const v = ch[start+j]; if(v<min) min=v; if(v>max) max=v;
    }
    const y1 = mid + min*mid; const y2 = mid + max*mid;
    ctx.moveTo(i, y1); ctx.lineTo(i, y2);
  }
  ctx.stroke();
  // attach selection handlers
  attachSelectionHandlers(canvas, audioBuffer, ch.length);
}

function attachSelectionHandlers(canvas, audioBuffer, samples){
  let isDown=false, startX=0, curX=0;
  const selectionInfo = document.getElementById('selectionInfo');
  function toSamples(x){ return Math.floor((x/canvas.width) * samples); }
  function renderSelection(){
    drawWaveform(audioBuffer); // redraw base
    if(isDown || _selection){
      const ctx = canvas.getContext('2d');
      const sx = isDown ? Math.min(startX, curX) : (_selection ? (_selection.startSample/samples*canvas.width) : 0);
      const ex = isDown ? Math.max(startX, curX) : (_selection ? (_selection.endSample/samples*canvas.width) : 0);
      ctx.fillStyle = 'rgba(13,110,253,0.15)'; ctx.fillRect(sx,0, ex-sx, canvas.height);
      ctx.strokeStyle = 'rgba(13,110,253,0.6)'; ctx.strokeRect(sx,2, ex-sx, canvas.height-4);
    }
  }
  canvas.onmousedown = e=>{ isDown=true; startX = (e.offsetX||e.clientX); curX = startX; };
  canvas.onmousemove = e=>{ if(!isDown) return; curX = (e.offsetX||e.clientX); renderSelection(); };
  canvas.onmouseup = e=>{ if(!isDown) return; isDown=false; curX = (e.offsetX||e.clientX); const s = toSamples(Math.min(startX, curX)); const ed = toSamples(Math.max(startX, curX)); _selection = {startSample: s, endSample: ed}; const sr = audioBuffer.sampleRate; const startTime = (s/sr).toFixed(2); const endTime = (ed/sr).toFixed(2); selectionInfo.textContent = `Selected: ${startTime}s — ${endTime}s`; renderSelection(); };
  // export button
  const exportBtn = document.getElementById('exportSelectionBtn');
  exportBtn.onclick = ()=>{ if(!_selection || !_lastAudioBuffer){ alert('No selection made'); return; } exportSelection(_selection); };
}

function exportSelection(selection){
  const buf = _lastAudioBuffer;
  const s = selection.startSample; const e = selection.endSample;
  const len = e - s + 1;
  const newBuf = _audioCtx.createBuffer(buf.numberOfChannels, len, buf.sampleRate);
  for(let ch=0; ch<buf.numberOfChannels; ch++){
    const data = buf.getChannelData(ch).slice(s, e+1);
    newBuf.copyToChannel(data, ch, 0);
  }
  const wav = audioBufferToWavBlob(newBuf);
  const fname = `selection_${Date.now()}.wav`;
  setFileInputFromBlob(wav, fname);
  document.getElementById('audioInfo').textContent = `Selection exported — ${fname}`;
  // redraw to show selection persisted
  drawWaveform(newBuf);
}

function trimSilence(audioBuffer, threshold=0.01, padding=0.05){
  const sr = audioBuffer.sampleRate;
  const chData = audioBuffer.numberOfChannels>0? audioBuffer.getChannelData(0) : new Float32Array(0);
  let start = 0, end = chData.length-1;
  for(let i=0;i<chData.length;i++){ if(Math.abs(chData[i])>threshold){ start=i; break; } }
  for(let i=chData.length-1;i>=0;i--){ if(Math.abs(chData[i])>threshold){ end=i; break; } }
  start = Math.max(0, start - Math.floor(padding*sr));
  end = Math.min(chData.length-1, end + Math.floor(padding*sr));
  const newLen = end - start +1;
  const out = new (audioBuffer.getChannelData(0).constructor)(newLen);
  for(let i=0;i<newLen;i++) out[i] = chData[start+i];
  // create new AudioBuffer mono
  const newBuf = _audioCtx.createBuffer(1, newLen, sr);
  newBuf.copyToChannel(out, 0, 0);
  return newBuf;
}

function audioBufferToWavBlob(buffer){
  const numOfChan = buffer.numberOfChannels;
  const length = buffer.length * numOfChan * 2 + 44;
  const buf = new ArrayBuffer(length);
  const view = new DataView(buf);
  function writeString(view, offset, string){ for(let i=0;i<string.length;i++) view.setUint8(offset+i, string.charCodeAt(i)); }
  let offset=0;
  writeString(view, offset, 'RIFF'); offset+=4;
  view.setUint32(offset, 36 + buffer.length * numOfChan * 2, true); offset+=4;
  writeString(view, offset, 'WAVE'); offset+=4;
  writeString(view, offset, 'fmt '); offset+=4;
  view.setUint32(offset, 16, true); offset+=4;
  view.setUint16(offset, 1, true); offset+=2;
  view.setUint16(offset, numOfChan, true); offset+=2;
  view.setUint32(offset, buffer.sampleRate, true); offset+=4;
  view.setUint32(offset, buffer.sampleRate * numOfChan * 2, true); offset+=4;
  view.setUint16(offset, numOfChan * 2, true); offset+=2;
  view.setUint16(offset, 16, true); offset+=2;
  writeString(view, offset, 'data'); offset+=4;
  view.setUint32(offset, buffer.length * numOfChan * 2, true); offset+=4;
  // write PCM samples
  let index = 0;
  const channels = [];
  for(let i=0;i<numOfChan;i++) channels.push(buffer.getChannelData(i));
  for(let i=0;i<buffer.length;i++){
    for(let ch=0; ch<numOfChan; ch++){
      const sample = Math.max(-1, Math.min(1, channels[ch][i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7FFF, true);
      offset += 2;
    }
  }
  return new Blob([view], {type: 'audio/wav'});
}

function setFileInputFromBlob(blob, filename){
  const file = new File([blob], filename, {type: blob.type});
  const dt = new DataTransfer(); dt.items.add(file);
  const fileInput = document.getElementById('fileInput'); fileInput.files = dt.files;
}

function showResult(j){
  document.getElementById('resultContent').classList.remove('d-none');
  document.getElementById('modelBadge').textContent = j.model || '';
  const pred = (j.prediction||'').toUpperCase();
  const conf = Math.round((j.confidence||0)*10000)/100;
  const predEl = document.getElementById('predictionText');
  predEl.textContent = `${pred} (${conf}%)`;
  const bar = document.getElementById('confidenceBar');
  bar.style.width = `${conf}%`;
  bar.textContent = `${conf}%`;
  if(conf>60){
    bar.classList.remove('bg-danger'); bar.classList.add('bg-success');
  } else if(conf>40){
    bar.classList.remove('bg-danger'); bar.classList.add('bg-warning');
  } else { bar.classList.remove('bg-success','bg-warning'); bar.classList.add('bg-danger'); }

  const interp = document.getElementById('interpretation');
  if(j.prediction==='fake') interp.textContent = 'Model prediction: likely AI-generated (synthetic)';
  else interp.textContent = 'Model prediction: likely genuine human speech';

  document.getElementById('rawInfo').textContent = JSON.stringify(j, null, 2);
}
