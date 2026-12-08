import {useEffect,useState} from 'react';
import type {GingivitisPreviewResponse,MioGradcamResponse,MioPreviewResponse} from '../types';
import {GingivitisPipelineReport} from './PipelineReport';
import {Understanding, plainGingivitis} from './result/Plain';
import {GingivitisOverview,GingivitisRegionDetail} from './result/Summaries';

const API=(import.meta.env.VITE_API_URL as string|undefined)?.replace(/\/$/,'')||'http://127.0.0.1:8000';
const colors=['#75d5ff','#69e59b','#ffd166','#ff9f43','#ff5c7a'];
const mgiMeaning:Record<string,string>={MGI0:'No visible inflammation finding',MGI1:'Mild visible inflammatory changes',MGI2:'Moderate visible inflammatory changes',MGI3:'Marked visible inflammatory changes',MGI4:'Severe visible inflammatory changes'};

export default function GingivitisPreviewPanel({imageId,imageFile,imageSrc,onBack}:{imageId:string;imageFile:File;imageSrc:string;onBack:()=>void}){
 const[result,setResult]=useState<GingivitisPreviewResponse|null>(null);
 const[error,setError]=useState('');
 const[selectedId,setSelectedId]=useState<number|null>(null);
 const[mioGradcam,setMioGradcam]=useState<MioGradcamResponse|null>(null);
 const[gradcamLoading,setGradcamLoading]=useState(false);
 const[mio,setMio]=useState<MioPreviewResponse|null>(null);

 useEffect(()=>{
  const controller=new AbortController(),body=new FormData();
  body.append('file',imageFile);setResult(null);setMio(null);setError('');setSelectedId(null);setMioGradcam(null);
  fetch(`${API}/analysis/gingivitis-preview?image_id=${encodeURIComponent(imageId)}`,{method:'POST',body,signal:controller.signal})
   .then(async response=>{const value=await response.json();if(!response.ok)throw new Error(value.detail||'Gingivitis screening failed.');return value as GingivitisPreviewResponse})
   .then(value=>{if(!controller.signal.aborted){const rank=(d:typeof value.detections[number])=>d.label?Number(d.label.replace('MGI','')):-1;const best=[...value.detections].sort((a,b)=>rank(b)-rank(a))[0];setResult(value);setSelectedId(best?.detection_id??null)}})
   .catch(reason=>{if(!controller.signal.aborted)setError(String(reason.message||reason))});
  const mioBody=new FormData();mioBody.append('file',imageFile);
  fetch(`${API}/analysis/mio-preview?image_id=${encodeURIComponent(imageId)}`,{method:'POST',body:mioBody,signal:controller.signal})
   .then(async response=>{const value=await response.json();if(!response.ok)throw new Error(value.detail||'MIO screen unavailable.');return value as MioPreviewResponse})
   .then(value=>{if(!controller.signal.aborted)setMio(value)})
   .catch(()=>{if(!controller.signal.aborted)setMio(null)});
  return()=>controller.abort();
 },[imageId,imageFile]);

 useEffect(()=>{
  if(!result||result.model_status!=='available'){setMioGradcam(null);return}
  const controller=new AbortController(),body=new FormData();
  body.append('file',imageFile);setMioGradcam(null);setGradcamLoading(true);
  fetch(`${API}/analysis/mio-gradcam?image_id=${encodeURIComponent(imageId)}`,{method:'POST',body,signal:controller.signal})
   .then(async response=>{const value=await response.json();if(!response.ok)throw new Error(value.detail||'MIO heatmap failed.');return value as MioGradcamResponse})
   .then(value=>{if(!controller.signal.aborted)setMioGradcam(value)})
   .catch(reason=>{if(!controller.signal.aborted)setMioGradcam({image_id:imageId,status:'unavailable',model_version:'mio-pretrain-v1-clean-resnet18',scope:'Whole-image MIO attention; not a lesion boundary or diagnosis.',reason:String(reason.message||reason)})})
   .finally(()=>{if(!controller.signal.aborted)setGradcamLoading(false)});
  return()=>controller.abort();
 },[result,imageId,imageFile]);

 const selected=result?.detections.find(item=>item.detection_id===selectedId)??null;
 const distribution=result?.detections.reduce<Record<string,number>>((counts,item)=>item.label?{...counts,[item.label]:(counts[item.label]||0)+1}:counts,{})??{};
 const gradedCount=result?.summary?.graded_detection_count??Object.values(distribution).reduce((sum,value)=>sum+value,0);

 if(result?.model_status==='available'&&!error)return <GingivitisPipelineReport result={result} mio={mio} imageName={imageFile.name} imageSrc={imageSrc} imageFile={imageFile} onBack={onBack} clinicalOutputOnly mioHeatmapUrl={mioGradcam?.status==='available'?mioGradcam.overlay_url:undefined} mioHeatmapLabel={mioGradcam?.status==='available'?mioGradcam.target_label:undefined}/>;
 return <section className="results-page gingivitis-preview-page">
  <div className="results-heading"><div><span className="eyebrow">INTRAORAL PHOTO PROTOTYPE</span><h2>Gingival inflammation screening</h2><p>Screening of a validated color intraoral photograph.</p></div><div className="pl-actions" style={{margin:0}}><button className="secondary-btn" onClick={onBack}>Back to Image Review</button></div></div>
  <div className="research-disclaimer"><strong>Experimental model output.</strong> MGI categories and boxes are estimates from visible image features, not a definitive diagnosis. Low-confidence grades are withheld. A professional dental examination is required.</div>
  {!result&&!error&&<p role="status">Loading the gingivitis model and analyzing the photograph…</p>}
  {error&&<p className="save-error" role="alert">{error}</p>}
  {result?.model_status==='unavailable'&&<p className="save-error" role="alert">Model unavailable. {result.model_error}</p>}
  {result?.fallback_reason&&<p className="save-error" role="status">Two-stage model fallback active: {result.fallback_reason}</p>}
  {result?.model_status==='available'&&<><GingivitisOverview summary={{...result.summary,graded_detection_count:gradedCount}} regionCount={result.detections.length} distribution={distribution}/><div className="gingivitis-preview-layout">
   <svg viewBox={`0 0 ${result.width} ${result.height}`} className="anatomy-overlay-canvas gingivitis-region-canvas" role="img" aria-label="Select a marked gingival region to inspect its finding"><image href={imageSrc} width={result.width} height={result.height}/>{result.detections.map(item=>{const[x1,y1,x2,y2]=item.bbox,grade=item.class_id??item.candidate_class_id??-1,color=item.grade_status==='uncertain'?'#a7b0bd':colors[grade]||'#fff',active=item.detection_id===selectedId,label=item.label??'Grade uncertain';return <g key={item.detection_id} className={`gingivitis-region ${active?'selected':''}`} role="button" tabIndex={0} aria-label={`Select region ${item.detection_id}, ${label}`} onClick={()=>setSelectedId(item.detection_id)} onKeyDown={event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();setSelectedId(item.detection_id)}}}><rect x={x1} y={y1} width={x2-x1} height={y2-y1} fill={active?color:'transparent'} fillOpacity={active?.16:0} stroke={color} strokeWidth={Math.max(active?5:2,result.width/(active?220:350))}/><rect x={x1} y={Math.max(0,y1-28)} width={Math.max(150,(x2-x1)*.65)} height="28" fill={color} opacity={active?1:.78}/><text x={x1+6} y={Math.max(18,y1-8)} className="gingivitis-box-label">Region {item.detection_id} · {label}</text></g>})}</svg>
   <aside className={`screening-findings ${result.detections.length?'has-findings':'no-findings'}`}><span className="eyebrow">REGION INSPECTOR</span>{result.detections.length?<><p>Choose a marked box or a region below to inspect its individual finding.</p><div className="mgi-region-selector" role="list" aria-label="Detected MGI regions">{result.detections.map(item=><button type="button" role="listitem" className={item.detection_id===selectedId?'selected':''} key={item.detection_id} onClick={()=>setSelectedId(item.detection_id)}><span>Region {item.detection_id}</span><b>{item.label??'Grade uncertain'}</b></button>)}</div>{selected&&<section className="selected-mgi-finding" aria-live="polite"><span className="eyebrow">SELECTED REGION {selected.detection_id}</span><h4>{selected.category}</h4>{selected.label?<strong>{selected.label}: {mgiMeaning[selected.label]||selected.category}</strong>:<strong>The candidate grade was withheld because its confidence did not reach the provisional threshold.</strong>}<GingivitisRegionDetail selected={selected}/></section>}</>:<p>This does not rule out inflammation or disease.</p>}<p className="finding-recommendation">{result.recommendation}</p></aside>
  </div><details><summary>Model details and limitations</summary><p>{result.model_version} · region threshold {result.confidence_threshold.toFixed(2)}{result.grade_confidence_threshold!==undefined?` · provisional grade threshold ${result.grade_confidence_threshold.toFixed(2)}`:''} · {result.device?.toUpperCase()}</p><ul>{result.limitations?.map(item=><li key={item}>{item}</li>)}</ul></details></>}
  {result?.model_status==='available'&&gradcamLoading&&<p role="status">Generating the MIO whole-image heatmap…</p>}
  {result?.model_status==='available'&&mioGradcam?.status==='available'&&mioGradcam.overlay_url&&<section className="gradcam-card"><div><span className="eyebrow">MODEL EXPLANATION · MIO WHOLE IMAGE</span><h3>MIO attention heatmap</h3><p>Warm colors show image features that influenced the MIO whole-image class {mioGradcam.target_label}. This is not a lesion boundary, regional MGI grade, or diagnosis.</p>{mioGradcam.confidence!==undefined&&<small>MIO class confidence {(mioGradcam.confidence*100).toFixed(1)}%</small>}</div><img src={mioGradcam.overlay_url} alt="MIO whole-image attention heatmap"/><small>{mioGradcam.scope}</small></section>}
  {result?.model_status==='available'&&mioGradcam?.status==='unavailable'&&<p className="save-error" role="status">MIO heatmap unavailable: {mioGradcam.reason}</p>}
  {result?.model_status==='available'&&<Understanding kind="gingivitis" plain={plainGingivitis({regionCount:result.detections.length,top:result.summary?.highest_visible_mgi??null,graded:gradedCount,withheld:result.summary?.uncertain_grade_count??0})}/>}
 </section>;
}
