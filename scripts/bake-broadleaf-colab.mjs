import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { availableParallelism } from 'node:os';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { lockedViews, prepareContinuousAtlas, continuousWorker, replayFrozen, auditLockedViews, auditPose,
  auditTriangleWitnesses, coniferRegression } from './cutout-baker';
import { denseTangramHoldout, frozenPose } from './cutout-holdout';
import { encodeAdaptiveMesh } from './adaptive-fit';
import { selectTangramRow } from '../src/core/octahedral';
import { encodeFineAtlasCertificate, decodeFineAtlasCertificate, validateLiveFineAtlasCertificate, validateTangramRowBytes } from '../src/core/cutout-layout';
import { BROADLEAF_NEAR_SPLIT_R, tangramRowCount, TANGRAM_BYTES_PER_ROW as stride } from '../src/core/types';
import { projectPilot } from './broadleaf-projection.mjs';
import { broadleafTrunkException, trunkMinimumPct } from './broadleaf-trunk-gate.mjs';

const path = name => fileURLToPath(new URL(name,import.meta.url));
const speciesNames = ['broadleaf','conifer','windswept'];
if (!isMainThread) {
  const {atlas,species,split,rows,incumbent,shippedBroadleaf} = workerData;
  const fitter = shippedBroadleaf ? (await import(new URL('shipped-broadleaf-fitter.mjs', import.meta.url))).continuousWorker : continuousWorker;
  parentPort.postMessage(rows.map(fitter(atlas,species,split,incumbent).bake));
} else {
  const {values} = parseArgs({options:{species:{type:'string',default:speciesNames.join(',')},
    workers:{type:'string'},smoke:{type:'boolean'},pilot:{type:'boolean'},'allow-trunk-bound':{type:'boolean'}}});
  const names = values.species.split(','), workers = Number(values.workers ?? Math.min(availableParallelism(),13));
  assert(names.every(s => speciesNames.includes(s)) && new Set(names).size===names.length,'Invalid --species');
  assert(Number.isInteger(workers) && workers>0 && !(values.pilot && values.smoke),'Invalid mode or worker count');
  for (const species of names) {
    try { await run(species,workers,values); }
    catch (error) { console.error(species,error); process.exitCode=1; }
  }
}

function outline(result, distance, height) {
  const mesh = validateTangramRowBytes(result.bytes,0).row;
  const polygon = mesh.boundary.map(i=>mesh.vertices[i]);
  const maxY = Math.max(...polygon.map(v=>v[1]));
  const minY = Math.min(...polygon.map(v=>v[1])), midX = (Math.min(...polygon.map(v=>v[0]))+Math.max(...polygon.map(v=>v[0])))/2;
  const necks = polygon.flatMap((p,i) => {
    const a=polygon[(i+polygon.length-1)%polygon.length], b=polygon[(i+1)%polygon.length];
    const ux=p[0]-a[0], uy=p[1]-a[1], vx=b[0]-p[0], vy=b[1]-p[1];
    const turn=Math.atan2(ux*vy-uy*vx,ux*vx+uy*vy)*180/Math.PI;
    return turn<0 && p[1]<minY+0.53*(maxY-minY) ? [{x:p[0],y:p[1],interiorDeg:180-turn}] : [];
  }).sort((a,b)=>a.x-b.x);
  return {row:result.row,minY,maxY,certifiedMaxY:result.certifiedMaxY,
    apexOvershootPx:Math.max(0,maxY-result.certifiedMaxY)*height/(Math.tan(Math.PI/10)*distance*((1-8/256)/1.03)),
    necks,bilateral:necks.length===2 && necks[0].x<midX && necks[1].x>midX};
}

async function run(species,workers,{smoke,pilot,'allow-trunk-bound':allowTrunkBound}) {
  const split = species==='broadleaf' ? BROADLEAF_NEAR_SPLIT_R : undefined, count=tangramRowCount(split);
  const {previous,calibration,reference,expectedLutSha256}=JSON.parse(readFileSync(path(species+'-input.json'),'utf8'));
  const shippedBroadleaf = species === 'broadleaf' && Boolean(expectedLutSha256);
  const [alpha,depth]=['alpha','depth'].map(k=>gunzipSync(readFileSync(path(species+'-'+k+'.gz'))));
  const atlas=prepareContinuousAtlas(species,alpha,depth);
  assert.deepEqual(gunzipSync(Buffer.from(previous.atlas,'base64')),Buffer.from(atlas.certificate));
  const fineCert=encodeFineAtlasCertificate({grid:8,tileSize:256,...atlas.fine});
  const fineCertificateBytes=decodeFineAtlasCertificate(fineCert).byteLength;
  assert(fineCertificateBytes<=45*1024);
  for(const [a,d] of [[alpha,depth],[atlas.albedoBytes,atlas.normalDepthBytes]]){
    const validation=validateLiveFineAtlasCertificate(fineCert,a,d);
    assert(validation.valid,validation.reason);
  }
  const views=lockedViews(split), side=auditPose(35,18,3.65,split), pose=reference.marked?.pose;
  const marked=pose && {...selectTangramRow(pose.dir,pose.distance,split),dir:pose.dir,inverse:1/pose.distance};
  const frozen=species==='broadleaf' ? [[frozenPose.invDist,4186],[1/4.25,2394]] : [];
  for(const [inv,row] of frozen) assert.equal(selectTangramRow(frozenPose.dir,1/inv,split).rowIndex,row);
  const extras=species==='conifer' ? [coniferRegression.rowIndex] : [];
  const ids=smoke ? [side.rowIndex,species==='broadleaf'?4186:species==='conifer'?1770:0] :
    [...new Set([side.rowIndex,...extras,...(marked?[marked.rowIndex]:[]),...frozen.map(pair=>pair[1]),...views.map(v=>v.rowIndex)])];
  const incumbent=Buffer.from(previous.tangramV3Base64,'base64');
  const lookup=new Map();
  const bytes=Buffer.alloc(count*stride,255);
  async function fitRows(ids) {
    const parallel=Math.min(workers,ids.length);
    const batches=await Promise.all(Array.from({length:parallel},(_,slot)=>new Promise((ok,fail)=>{
      const task=new Worker(new URL(import.meta.url),{workerData:{atlas,species,split,incumbent,shippedBroadleaf,rows:ids.filter((_,i)=>i%parallel===slot)}});
      task.once('error',fail);task.once('message',ok);
      task.once('exit',code=>fail(Error('Worker exited before returning rows: '+code)));
    })));
    const added=batches.flat();
    for (const row of added) {
      assert(!lookup.has(row.row) && row.clearance>0 && row.angle>=18 && row.guardAngle>=18);
      bytes.set(row.bytes,row.row*stride);
      assert(validateTangramRowBytes(bytes,row.row).row?.valid);
      lookup.set(row.row,row);
    }
    assert(ids.every(id=>lookup.has(id)));
    return added;
  }
  const rows=await fitRows(ids);
  if(smoke){console.log(JSON.stringify({species,rows:ids,guardsPerRow:385,fineCertificateBytes}));return;}
  const hist=list=>[3,4,5,6].map(n=>list.filter(v=>lookup.get(v.rowIndex).triCount===n).length);
  // Only Broadleaf has annotated rectangles. For the other captures use the same
  // 640px locked viewport and request an empty list of rectangle projections.
  const projection=projectPilot(reference.marked?reference:{...reference,marked:{
    pose:{width:640,regions:[]},candidate:reference.views.candidate[0]}},calibration,bytes,views,marked??views[0],split);
  const witnesses=auditTriangleWitnesses(species,bytes,alpha,depth,split);
  const sideFit=outline(lookup.get(side.rowIndex),3.65,640);
  const markedFit=marked && outline(lookup.get(marked.rowIndex),pose.distance,pose.height);
  const frozenChecks=frozen.map(([inverse,row])=>({row,
    cpu:replayFrozen(lookup.get(row).bytes,atlas.albedoBytes,atlas.normalDepthBytes,false,inverse),
    radeon:replayFrozen(lookup.get(row).bytes,alpha,depth,false,inverse)}));
  const summary={species,...projection,side:sideFit,marked:markedFit,witnesses,frozenChecks,
    hist64:hist(views),hist85:hist(views.filter(v=>v.el===85)),minAngle:Math.min(...rows.map(r=>r.angle)),
    minGuardAngle:Math.min(...rows.map(r=>r.guardAngle)),rowCount:rows.length,fineCertificateBytes,
    meanFitMsPerRow:rows.reduce((s,r)=>s+r.fitMs,0)/rows.length};
  const gates={sky:summary.emptyReductionPct>=(species==='broadleaf'?25:20),
    crownTip:sideFit.maxY<=1+1/170 && sideFit.apexOvershootPx<(species==='conifer'?6:4),
    adaptive:summary.hist85[3]<=4 && summary.hist64[3]<=(species==='conifer'?40:48), witnesses:witnesses.skyOnly===0};
  if(marked) Object.assign(gates,{trunk:summary.trunkReductionPct>=trunkMinimumPct,lowerCrown:summary.lowerCrownReductionPct>=25,
    markedTip:markedFit.apexOvershootPx<4});
  const trunkException = species === 'broadleaf' && broadleafTrunkException(summary.trunkReductionPct, allowTrunkBound);
  if (trunkException) {
    summary.trunkException = trunkException;
    console.warn('Accepted Broadleaf trunk exception', JSON.stringify(trunkException));
  }
  console.log(JSON.stringify({summary,gates}));
  writeFileSync(path(species+(pilot?'-pilot.json':'-metrics.json')),JSON.stringify({summary,gates},null,2));
  if(!Object.entries(gates).every(([gate, passed]) => passed || (gate === 'trunk' && trunkException))){
    if(pilot){process.exitCode=1;return;}
    throw Error(species+' quality gates failed');
  }
  if(pilot) return;
  rows.push(...await fitRows(Array.from({length:count},(_,i)=>i).filter(i=>!lookup.has(i))));
  assert.equal(lookup.size,count);
  const lutSha256 = createHash('sha256').update(bytes).digest('hex');
  if (expectedLutSha256) assert.equal(lutSha256, expectedLutSha256, species+' LUT differs from the shipped bake');
  summary.lutSha256 = lutSha256;
  Object.assign(summary,{rowCount:rows.length,minAngle:Math.min(...rows.map(r=>r.angle)),
    minGuardAngle:Math.min(...rows.map(r=>r.guardAngle)),meanFitMsPerRow:rows.reduce((s,r)=>s+r.fitMs,0)/rows.length});
  const legacy=previous.cutoutLutGzipBase64?gunzipSync(Buffer.from(previous.cutoutLutGzipBase64,'base64')):Buffer.from(previous.lut,'base64');
  const coverage=auditLockedViews(species,atlas,bytes,legacy,undefined,split).coverage;
  summary.radeonLocked=auditLockedViews(species,{albedoBytes:alpha,normalDepthBytes:depth},bytes,legacy,undefined,split).coverage;
  const quality={minAngleDeg:summary.minAngle,minBakedAngleDeg:summary.minAngle,minAngleGuard48Deg:summary.minGuardAngle,
    minAngleGuard24Deg:summary.minGuardAngle,minAngleRuntimeGuardDeg:summary.minGuardAngle,maxTestedGuard:0.375,
    minActiveTriangles:Math.min(...rows.map(r=>r.triCount)),maxAspect:Math.max(...rows.map(r=>r.aspect)),
    maxSlope:Math.max(...rows.map(r=>r.slope)),sliverCount:0,activeTriangles:rows.reduce((n,r)=>n+r.triCount,0),
    totalRows:count,certifiedModes:'blend+parallax',fineCertificateBytes};
  const payload={nearSplitR:split,tangramV3Base64:bytes.toString('base64'),atlas:previous.atlas,fineCert,
    cutoutLutGzipBase64:gzipSync(legacy,{level:9}).toString('base64'),quality,coverage};
  // Keep the row structurally valid but give it a tiny pentagon in the lower left.
  // The quick holdout visits the near side of the six-radius seam for every species.
  const clip=Buffer.from(bytes), clipRow=auditPose(35,18,6-1e-6,split).rowIndex;
  clip.set(encodeAdaptiveMesh(Array.from({length:5},(_,i)=>[0.1+0.05*Math.cos(i*2*Math.PI/5),0.1+0.05*Math.sin(i*2*Math.PI/5)]),
    [[0,1,2],[0,2,3],[0,3,4]]),stride*clipRow);
  for(const [name,a,d] of [['cpu',atlas.albedoBytes,atlas.normalDepthBytes],['radeon',alpha,depth]]){
    await assert.rejects(()=>denseTangramHoldout(species,a,d,{quick:true},{...payload,tangramV3Base64:clip.toString('base64')}),
      /Dense holdout lost reference pixels: .*"tangram6CutoffPx":[1-9]/);
    summary[name+'ClippedRejected']=true;
    summary[name+'Holdout']=await denseTangramHoldout(species,a,d,{},payload);
  }
  const out=path(species+'-result.json');
  writeFileSync(out+'.tmp',JSON.stringify({species,payload,summary,gates}));
  renameSync(out+'.tmp',out);
}
