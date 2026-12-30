/* Cuts one piece of clothing out of its photo. Runs in a background worker (or on the page if a worker is refused).
   In: the photo's pixels. Out: the clothes alone with soft see-through edges, and the box they fill; or {why} if it is not sure enough. */
import * as ort from './ort.js';
const S=320;let session;
export async function start(wasm,model){
  ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;ort.env.wasm.wasmBinary=wasm;
  session??=ort.InferenceSession.create(new Uint8Array(model),{executionProviders:['wasm'],graphOptimizationLevel:'all'});await session}
// Average over a square of side 2r+1, quickly.
function blur(a,w,h,r){const t=new Float32Array(a.length),o=new Float32Array(a.length);
  for(let y=0;y<h;y++){let s=0,n=0;const R=y*w;for(let x=0;x<Math.min(r,w);x++){s+=a[R+x];n++}for(let x=0;x<w;x++){if(x+r<w){s+=a[R+x+r];n++}if(x-r-1>=0){s-=a[R+x-r-1];n--}t[R+x]=s/n}}
  for(let x=0;x<w;x++){let s=0,n=0;for(let y=0;y<Math.min(r,h);y++){s+=t[y*w+x];n++}for(let y=0;y<h;y++){if(y+r<h){s+=t[(y+r)*w+x];n++}if(y-r-1>=0){s-=t[(y-r-1)*w+x];n--}o[y*w+x]=s/n}}
  return o}
// Resize one channel smoothly. Averages when shrinking, blends when growing.
function scale(a,w,h,W,H){const o=new Float32Array(W*H),kx=w/W,ky=h/H;if(kx>1||ky>1)a=blur(a,w,h,Math.max(1,Math.round(Math.max(kx,ky)/2)));
  for(let y=0;y<H;y++){const v=Math.min(h-1,Math.max(0,(y+.5)*ky-.5)),y0=v|0,y1=Math.min(h-1,y0+1),fy=v-y0;for(let x=0;x<W;x++){const u=Math.min(w-1,Math.max(0,(x+.5)*kx-.5)),x0=u|0,x1=Math.min(w-1,x0+1),fx=u-x0;
    o[y*W+x]=(a[y0*w+x0]*(1-fx)+a[y0*w+x1]*fx)*(1-fy)+(a[y1*w+x0]*(1-fx)+a[y1*w+x1]*fx)*fy}}return o}
// Shrink one channel while keeping it crisp (Lanczos). The outline finder is much better with a crisp picture.
function shrink(a,w,h,W,H){
  const pass=(src,n,m,lines,get,out)=>{const k=n/m,f=Math.max(1,k),R=3*f,z=x=>{x=Math.abs(x);if(x<1e-6)return 1;if(x>=3)return 0;x*=Math.PI;return 3*Math.sin(x)*Math.sin(x/3)/(x*x)};
    for(let i=0;i<m;i++){const c=(i+.5)*k-.5,from=Math.max(0,Math.ceil(c-R)),to=Math.min(n-1,Math.floor(c+R)),v=[];let t=0;for(let j=from;j<=to;j++){const q=z((j-c)/f);v.push(q);t+=q}
      for(let l=0;l<lines;l++){let s=0;for(let j=from;j<=to;j++)s+=src[get(j,l)]*v[j-from];out(i,l,s/t)}}};
  const t=new Float32Array(W*h),o=new Float32Array(W*H);pass(a,w,W,h,(j,l)=>l*w+j,(i,l,v)=>t[l*W+i]=v);pass(t,h,H,W,(j,l)=>j*W+l,(i,l,v)=>o[i*W+l]=Math.min(1,Math.max(0,v)));return o}
// A patch the finder half doubted, fully inside the piece, is part of it: an insole, a print, a pocket.
function fillHoles(m){
  const seen=new Uint8Array(S*S);let whole=0;for(const v of m)if(v>=.5)whole++;
  for(let i=0;i<S*S;i++){if(m[i]>=.5||seen[i])continue;const at=[i];let sum=0,edge=false;seen[i]=1;
    for(let q=0;q<at.length;q++){const j=at[q],x=j%S,y=j/S|0;sum+=m[j];if(!x||!y||x===S-1||y===S-1)edge=true;
      for(const k of[x?j-1:-1,x<S-1?j+1:-1,y?j-S:-1,y<S-1?j+S:-1])if(k>=0&&!seen[k]&&m[k]<.5){seen[k]=1;at.push(k)}}
    if(!edge&&at.length<whole*.1&&sum/at.length>.12)for(const j of at)m[j]=1}}
// Keep the main piece (or pair). Drop bits of other things that poke in from the edge of the photo.
function mainPiece(m){
  const id=new Int32Array(S*S),parts=[],stack=[];
  for(let i=0;i<S*S;i++){if(m[i]<.5||id[i])continue;const p={n:0,x:0,y:0,edge:0,id:parts.length+1};stack.push(i);id[i]=p.id;
    while(stack.length){const j=stack.pop(),x=j%S,y=j/S|0;p.n++;p.x+=x;p.y+=y;if(x<2||y<2||x>S-3||y>S-3)p.edge++;
      for(const k of[x&&j-1,x<S-1&&j+1,y&&j-S,y<S-1&&j+S])if(k!==false&&k>=0&&!id[k]&&m[k]>=.5){id[k]=p.id;stack.push(k)}}
    parts.push(p)}
  if(!parts.length)return null;
  for(const p of parts)p.score=p.n*(1.4-Math.hypot(p.x/p.n/S-.5,p.y/p.n/S-.5)*1.6)*(p.edge>8?.6:1);
  const top=parts.reduce((a,b)=>b.score>a.score?b:a),keep=new Set(parts.filter(p=>p===top||p.n>top.n*(p.edge>4?.7:.12)).map(p=>p.id)),k=new Float32Array(S*S);
  for(let i=0;i<S*S;i++)k[i]=keep.has(id[i])?1:0;
  const wide=blur(k,S,S,4);for(let i=0;i<S*S;i++)k[i]=Math.min(1,wide[i]*3.5);return{k,size:[...parts].filter(p=>keep.has(p.id)).reduce((n,p)=>n+p.n,0)/(S*S)}}
export async function clean({data,w,h}){
  const N=w*h,c=[0,1,2].map(k=>{const a=new Float32Array(N);for(let i=0;i<N;i++)a[i]=data[i*4+k]/255;return a}),input=new Float32Array(3*S*S);
  c.forEach((a,k)=>{const s=shrink(a,w,h,S,S),m=[.485,.456,.406][k],d=[.229,.224,.225][k];for(let i=0;i<S*S;i++)input[k*S*S+i]=(s[i]-m)/d});
  const net=await session,r=await net.run({[net.inputNames[0]]:new ort.Tensor('float32',input,[1,3,S,S])}),raw=r[net.outputNames[0]].data,mask=Float32Array.from(raw);
  let lo=1,hi=0;for(const v of mask){if(v<lo)lo=v;if(v>hi)hi=v}
  if(hi<.6)return{why:'unsure'};for(let i=0;i<S*S;i++)mask[i]=(mask[i]-lo)/(hi-lo);fillHoles(mask);
  const main=mainPiece(mask);if(!main||main.size<.03)return{why:'small'};if(main.size>.93)return{why:'full'};
  let grey=0,firm=0;for(let i=0;i<S*S;i++){mask[i]*=main.k[i];if(mask[i]>.2&&mask[i]<.8)grey++;if(mask[i]>=.8)firm++}
  if(grey>firm*.45)return{why:'unsure'};
  // Pull the rough outline onto the real edge in the photo (a guided filter), then firm it up.
  const g=new Float32Array(N);for(let i=0;i<N;i++)g[i]=.3*c[0][i]+.59*c[1][i]+.11*c[2][i];
  const p=scale(mask,S,S,w,h),R=Math.max(3,Math.round(Math.max(w,h)/110)),mul=(a,b)=>{const o=new Float32Array(N);for(let i=0;i<N;i++)o[i]=a[i]*b[i];return o},B=a=>blur(a,w,h,R);
  const mg=B(g),mp=B(p),gp=B(mul(g,p)),gg=B(mul(g,g)),a=new Float32Array(N),b=new Float32Array(N);
  for(let i=0;i<N;i++){a[i]=(gp[i]-mg[i]*mp[i])/(gg[i]-mg[i]*mg[i]+.0025);b[i]=mp[i]-a[i]*mg[i]}
  const A=B(a),D=B(b);let alpha=new Float32Array(N);for(let i=0;i<N;i++)alpha[i]=Math.min(1,Math.max(0,A[i]*g[i]+D[i]));
  alpha=blur(blur(alpha,w,h,1),w,h,1);for(let i=0;i<N;i++){const t=Math.min(1,Math.max(0,(alpha[i]-.45)/.35));alpha[i]=t*t*(3-2*t)}
  // Edge pixels still carry some floor color. Give them the color of the cloth just inside.
  const solid=new Float32Array(N);for(let i=0;i<N;i++)solid[i]=alpha[i]>.98?1:0;const inside=blur(blur(solid,w,h,2),w,h,2);
  for(const ch of c){const near=blur(blur(mul(ch,solid),w,h,2),w,h,2);for(let i=0;i<N;i++)if(alpha[i]<.98&&inside[i]>.01)ch[i]=near[i]/inside[i]}
  // Even, brighter light. Only brightness changes, by the same amount for every color, so the clothes keep their real color.
  const hist=new Uint32Array(256);let count=0;for(let i=0;i<N;i++)if(solid[i]){hist[g[i]*255|0]++;count++}
  const at=q=>{let n=0;for(let v=0;v<256;v++)if((n+=hist[v])>=count*q)return v/255;return 1},high=at(.97),mid=at(.5),gain=Math.min(1.16,Math.max(1,.9/Math.max(.05,high))),lift=mid*gain<.45?.9:1;
  const out=new Uint8ClampedArray(N*4);let x0=w,y0=h,x1=0,y1=0;
  for(let i=0;i<N;i++){const l=Math.max(.004,g[i]),k=Math.min(Math.pow(Math.min(1,l*gain),lift)/l,1/Math.max(.004,c[0][i],c[1][i],c[2][i]));for(let j=0;j<3;j++)out[i*4+j]=c[j][i]*k*255;out[i*4+3]=alpha[i]*255;
    if(alpha[i]>.5){const x=i%w,y=i/w|0;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y}}
  return x1>x0&&y1>y0?{data:out,w,h,box:[x0,y0,x1+1,y1+1]}:{why:'small'}}
if(typeof WorkerGlobalScope!=='undefined'&&self instanceof WorkerGlobalScope)self.onmessage=async({data:m})=>{try{
  if(m.wasm){await start(m.wasm,m.model);return postMessage({ready:true})}
  const r=await clean(m);postMessage({id:m.id,...r},r.data?[r.data.buffer]:[])}catch(e){postMessage({id:m.id,error:String(e)})}};
