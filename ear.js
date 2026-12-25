/* 태블릿 안에서 도는 귀: 말을 글로 적고, 낱말마다 시각과 또렷함을 재고, 멈춘 곳과 높낮이를 본다. 소리는 이 기기 밖으로 나가지 않는다 */
import * as ort from './asr/ort.wasm.min.mjs';
const SR=16000,N=512,W=400,H=160,M=80,FT=.08;let S=null,V=[],BL=1024,rtf=.2;

/* ---- 소리 → 멜 스펙트로그램 ---- */
const win=Float32Array.from({length:W},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(W-1)));
const mel=(()=>{const hz2=f=>f<1000?f*3/200:15+Math.log(f/1000)/(Math.log(6.4)/27),m2=m=>m<15?m*200/3:1000*Math.exp((m-15)*Math.log(6.4)/27),b=hz2(8000),p=Array.from({length:M+2},(_,i)=>m2(b*i/(M+1))),o=[];
  for(let k=0;k<M;k++){const l=p[k],c=p[k+1],r=p[k+2],e=2/(r-l),w=[];let s=-1;for(let i=0;i<=N/2;i++){const f=i*SR/N,v=Math.max(0,Math.min((f-l)/(c-l),(r-f)/(r-c)));if(v>0){if(s<0)s=i;w.push(v*e)}}o.push([s,Float32Array.from(w)])}return o})();
const cs=Float32Array.from({length:N/2},(_,i)=>Math.cos(2*Math.PI*i/N)),sn=Float32Array.from({length:N/2},(_,i)=>-Math.sin(2*Math.PI*i/N)),rev=Uint16Array.from({length:N},(_,i)=>{let r=0;for(let b=0;b<9;b++)r|=(i>>b&1)<<(8-b);return r});
function fft(re,im){for(let i=0;i<N;i++){const j=rev[i];if(j>i){const t=re[i];re[i]=re[j];re[j]=t}}
  for(let s=2;s<=N;s<<=1){const h=s>>1,q=N/s;for(let i=0;i<N;i+=s)for(let j=0,k=0;j<h;j++,k+=q){const a=i+j,b=a+h,tr=re[b]*cs[k]-im[b]*sn[k],ti=re[b]*sn[k]+im[b]*cs[k];re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti}}}
function feat(x){const L=x.length,T=Math.floor(L/H)+1,y=new Float32Array(L+N);y[N/2]=x[0];for(let i=1;i<L;i++)y[N/2+i]=x[i]-.97*x[i-1];const F=new Float32Array(M*T),re=new Float32Array(N),im=new Float32Array(N),o=(N-W)/2,P=new Float32Array(N/2+1);
  for(let t=0;t<T;t++){re.fill(0);im.fill(0);const s=t*H+o;for(let i=0;i<W;i++)re[o+i]=(y[s+i]||0)*win[i];fft(re,im);for(let i=0;i<=N/2;i++)P[i]=re[i]*re[i]+im[i]*im[i];for(let k=0;k<M;k++){const [a,w]=mel[k];let v=0;for(let i=0;i<w.length;i++)v+=P[a+i]*w[i];F[k*T+t]=Math.log(v+5.960464477539063e-8)}}
  for(let k=0;k<M;k++){let m=0,d=0;for(let t=0;t<T;t++)m+=F[k*T+t];m/=T;for(let t=0;t<T;t++)d+=(F[k*T+t]-m)**2;d=Math.sqrt(d/Math.max(1,T-1))+1e-5;for(let t=0;t<T;t++)F[k*T+t]=(F[k*T+t]-m)/d}return[F,T]}
/* 한 번에 하나씩만 돌린다 */
let lk=Promise.resolve(),gen=0;const probs=x=>{const p=lk.then(()=>probs0(x));lk=p.catch(()=>{});return p};
async function probs0(x){const t0=performance.now(),[F,T]=feat(x),r=await S.run({audio_signal:new ort.Tensor('float32',F,[1,M,T]),length:new ort.Tensor('int64',BigInt64Array.from([BigInt(T)]),[1])}),o=r.logprobs,d=(performance.now()-t0)/1000;if(x.length>SR*2)rtf=rtf*.6+.4*d/(x.length/SR);return{lp:o.data,n:o.dims[1],v:o.dims[2]}}

/* ---- 가장 그럴듯한 말: 낱말, 시작, 끝, 또렷함(0~1) ---- */
function words({lp,n,v},off=0,g=0){let p=BL;const o=[];let c=null;for(let i=0;i<n;i++){let b=0,q=-1e9;for(let j=0;j<v;j++){const z=lp[i*v+j];if(z>q){q=z;b=j}}
    if(b!==p&&b!==BL){const t=V[b],a=off+i*FT;if(/^[.,?!;:]+$/.test(t)){if(c)c.w+=t}else if(t[0]==='▁'||!c){c={w:t.replace('▁',''),s:a,e:a+FT,q:[q],f:[i,i]};if(c.w||t==='▁')o.push(c)}else{c.w+=t;c.e=a+FT;c.q.push(q);c.f[1]=i}}else if(b===p&&b!==BL&&c)c.e=off+(i+1)*FT;p=b}
  return o.filter(x=>x.w).map(x=>({w:x.w,s:x.s,e:x.e,g,f:x.f,p:Math.exp(x.q.reduce((a,b)=>a+b,0)/x.q.length)}))}
const join=L=>L.map(x=>x.w).join(' ');

/* ---- 정해진 문장에 맞춰 보기: 낱말마다 그 말로 들릴 만한 정도(g, 0이면 똑같이 들림) ---- */
let ix=null;function arcs(ws){if(!ix){ix=new Map;V.forEach((t,i)=>{if(i<BL)ix.set(t,i)})}const A=[];let nn=1,at=0;const node=[0];
  for(const w0 of ws){const end=nn++;for(const w of new Set([w0,w0[0].toUpperCase()+w0.slice(1),w0.toLowerCase()])){const s='▁'+w,pos=[at];for(let i=1;i<s.length;i++)pos[i]=nn++;pos[s.length]=end;for(let i=0;i<s.length;i++)for(let j=i+1;j<=Math.min(s.length,i+12);j++){const k=ix.get(s.slice(i,j));if(k!=null)A.push([k,pos[i],pos[j],node.length-1])}}
    for(const c of '.,?')if(ix.has(c))A.push([ix.get(c),end,end,node.length-1]);at=end;node.push(end)}return{A,nn,at}}
function force(P,ws){const{lp,n,v}=P,{A,nn,at}=arcs(ws),K=A.length,E=new Float64Array(K).fill(-1e9),B=new Float64Array(nn).fill(-1e9),into=Array.from({length:nn},()=>[]);A.forEach((a,k)=>into[a[2]].push(k));B[0]=0;const be=new Int32Array(n*K),bb=new Int32Array(n*nn);
  for(let t=0;t<n;t++){const E2=new Float64Array(K),B2=new Float64Array(nn);for(let k=0;k<K;k++){const a=A[k];let m=E[k],f=k;if(B[a[1]]>m){m=B[a[1]];f=-1-a[1]}for(const q of into[a[1]])if(A[q][0]!==a[0]&&E[q]>m){m=E[q];f=q}E2[k]=m+lp[t*v+a[0]];be[t*K+k]=f}
    for(let j=0;j<nn;j++){let m=B[j],f=-1-j;for(const q of into[j])if(E[q]>m){m=E[q];f=q}B2[j]=m+lp[t*v+BL];bb[t*nn+j]=f}E.set(E2);B.set(B2)}
  let bst=B[at],c=-1-at;for(const q of into[at])if(E[q]>bst){bst=E[q];c=q}const R=ws.map(w=>({w,s:null,e:0,a:0,b:0,n:0}));
  for(let t=n-1;t>=0;t--){let m=-1e9;for(let j=0;j<v;j++)if(lp[t*v+j]>m)m=lp[t*v+j];if(c>=0){const k=A[c][3],r=R[k];if(!/^[.,?]$/.test(V[A[c][0]])){r.s=t;if(!r.e)r.e=t+1;r.a+=lp[t*v+A[c][0]];r.b+=m;r.n++}c=be[t*K+c]}else c=bb[t*nn+(-1-c)]}
  return{sc:bst,W:R.map(r=>({w:r.w,s:(r.s??0)*FT,e:r.e*FT,g:r.n?(r.a-r.b)/r.n:-9,p:r.n?Math.exp(r.a/r.n):0}))}}

/* ---- 소리의 세기와 높낮이: 10ms마다 ---- */
function track(x){const F=Math.floor(x.length/H),db=new Float32Array(F),f0=new Float32Array(F);for(let i=0;i<F;i++){let s=0;for(let j=0;j<H;j++){const v=x[i*H+j];s+=v*v}db[i]=10*Math.log10(s/H+1e-10)}
  const y=new Float32Array(Math.floor(x.length/2));for(let i=1;i<y.length-1;i++)y[i]=.25*x[2*i-1]+.5*x[2*i]+.25*x[2*i+1];const w=300,lo=20,hi=112,sd=[...db].sort((a,b)=>a-b),p10=sd[F*.1|0]||-90,p95=sd[F*.95|0]||-30,th=Math.min(p95-10,Math.max(p10+6,p95-32));
  /* 10ms마다 그럴듯한 높이를 네 개까지 뽑고, 앞뒤가 가장 매끄럽게 이어지는 길을 고른다 */
  let pc=[[0,0,-1]],R=new Float32Array(hi+2);const tr=[];
  for(let i=0;i<F;i++){const c=[[0,0.5+(db[i]<p95-24?.12:0)]],a=i*80-(w>>1);if(db[i]>=th&&a>=0&&a+w+hi+1<y.length){let e0=0,m0=0;for(let j=0;j<w;j++)m0+=y[a+j];m0/=w;for(let j=0;j<w;j++)e0+=(y[a+j]-m0)**2;let e1=0;for(let j=0;j<w;j++)e1+=y[a+lo+j]**2;for(let l=lo;l<=hi+1;l++){let q=0;for(let j=0;j<w;j+=2)q+=(y[a+j]-m0)*y[a+l+j];R[l]=2*q/Math.sqrt(e0*e1+1e-12);e1+=y[a+l+w]**2-y[a+l]**2}
      const pk=[];for(let l=lo+1;l<=hi;l++)if(R[l]>.5&&R[l]>=R[l-1]&&R[l]>R[l+1]){const d=(R[l-1]-R[l+1])/(2*(R[l-1]-2*R[l]+R[l+1])||1),L=l+Math.max(-.5,Math.min(.5,d));pk.push([8000/L,Math.min(1,R[l])-.04*Math.log2(L/lo)])}pk.sort((p,q)=>q[1]-p[1]);c.push(...pk.slice(0,4))}
    const nc=c.map(([f,s])=>{let b=-1e9,k=0;pc.forEach(([g,v],j)=>{const t=v-(f&&g?.4*Math.abs(Math.log2(f/g)):f||g?.14:0);if(t>b){b=t;k=j}});return[f,b+s,k]});tr.push(nc);pc=nc}
  if(F){let k=0;pc.forEach((p,j)=>{if(p[1]>pc[k][1])k=j});for(let i=F-1;i>=0;i--){f0[i]=tr[i][k][0];k=tr[i][k][2]}}
  /* 아주 짧게 튄 값은 버린다 */
  const g=new Float32Array(F);for(let i=2;i<F-2;i++){if(!f0[i])continue;const a=[f0[i-2],f0[i-1],f0[i],f0[i+1],f0[i+2]].filter(Boolean).sort((p,q)=>p-q);if(a.length>2)g[i]=a[a.length>>1]}return{db,f0:g,th}}
const med=a=>{const b=a.filter(Boolean).sort((x,y)=>x-y);return b.length?b[b.length>>1]:0};
/* 이어 말한 길이, 멈춘 곳, 억양의 폭, 문장 끝의 오르내림 */
function measure(x,L){const T=track(x),n=L.length,sec=x.length/SR,out={sec:+sec.toFixed(1),n};if(!n)return out;const act=(a,b)=>{let c=0,v=0,k=0;for(let i=Math.max(0,a*100|0);i<Math.min(T.db.length,b*100|0);i++){k++;if(T.db[i]>T.th)c++;if(T.f0[i])v++}return k?[c/k,v/k]:[0,0]};
  /* 낱말의 끝은 다음 소리 앞에서 잦아드는 곳까지 늘린다 */
  for(let i=0;i<n;i++){const nx=i+1<n?L[i+1].s:sec;let e=Math.min(L[i].e,nx);while(e+.02<nx&&e-L[i].e<.6&&act(e,e+.03)[0]>.5)e+=.02;L[i].e=+e.toFixed(2)}
  const G=[];for(let i=0;i+1<n;i++){const d=L[i+1].s-L[i].e;if(d<.4)continue;const v=act(L[i].e+.05,L[i+1].s-.05);G.push({i,d:+d.toFixed(2),mid:!/[.?!,;:]$/.test(L[i].w),um:v[1]>.35&&d>.35})}
  let run=[],k=0;for(let i=0;i<n;i++){k++;if(i===n-1||G.some(g=>g.i===i&&g.d>=.5)){run.push(k);k=0}}const span=L[n-1].e-L[0].s,sil=G.reduce((a,g)=>a+g.d,0),m=med([...T.f0]),st=[];for(const f of T.f0)if(f)st.push(12*Math.log2(f/m));st.sort((a,b)=>a-b);
  let up=0,ends=0;for(let i=0;i<n;i++){if(!/[.]$/.test(L[i].w)&&i<n-1)continue;const a=L[i].e*100|0,f=[];for(let j=a-45;j<a;j++)if(T.f0[j])f.push(12*Math.log2(T.f0[j]/m));if(f.length<14)continue;const h=f.length>>1,q=y=>y.reduce((p,z)=>p+z,0)/y.length;ends++;if(q(f.slice(-Math.min(8,h)))-q(f.slice(0,Math.min(8,h)))>1.2)up++}
  return Object.assign(out,{wpm:Math.round(n/Math.max(1,span)*60),art:Math.round(n/Math.max(1,span-sil)*60),run:+(n/run.length).toFixed(1),mid:G.filter(g=>g.mid&&g.d>=.5).length,um:G.filter(g=>g.um).length,long:G.filter(g=>g.d>=2).length,mx:G.length?Math.max(...G.map(g=>g.d)):0,gaps:G.filter(g=>g.d>=.5).map(g=>[g.i,g.d,g.mid?1:0,g.um?1:0]),pr:st.length>40?+(st[st.length*.92|0]-st[st.length*.08|0]).toFixed(1):0,up,ends,clar:Math.round(100*L.reduce((a,w)=>a+w.p,0)/n)})}

/* ---- 말하는 동안: 숨 쉬는 곳마다 끊어 적는다 ---- */
let A=null,PS=[];const cat=(L,a,b)=>{const o=new Float32Array(b-a);let p=0;for(const c of L){const s=Math.max(a,p),e=Math.min(b,p+c.length);if(e>s)o.set(c.subarray(s-p,e-p),s-a);p+=c.length;if(p>=b)break}return o};
const fresh=()=>({c:[],n:0,at:0,W:[],r:new Float32Array(400).fill(-60),ri:0,rn:0,fl:-60,hi:-28,q:0,sp:false,vo:0,pt:0,busy:null,x:0});
function feed(x){const a=A;a.c.push(x);a.n+=x.length;for(let i=0;i+320<=x.length;i+=320){let s=0;for(let j=0;j<320;j++)s+=x[i+j]*x[i+j];const d=10*Math.log10(s/320+1e-10);/* 지난 8초에서 가장 조용한 때와 가장 큰 때를 자로 삼는다 */a.r[a.ri]=d;a.ri=(a.ri+1)%400;a.rn=Math.min(400,a.rn+1);if(a.rn>10&&a.ri%12===0){const z=[...a.r.subarray(0,a.rn)].sort((p,q)=>p-q);a.fl=z[z.length*.08|0];a.hi=Math.max(-46,z[z.length*.93|0])}const on=d>Math.max(Math.min(a.fl+7,a.hi-9),a.hi-27);if(on){a.q=0;a.vo++;a.sp=a.vo>4||a.sp}else a.q++}
  const len=(a.n-a.at)/SR,quiet=a.q*.02;if(!a.busy){if(a.sp&&((quiet>.55&&len>1.2)||len>17))a.busy=cut(quiet>.55?a.n-Math.max(0,(quiet-.25)*SR|0):a.n,true);else if(a.sp&&len>1&&(a.n-a.pt)/SR>Math.max(1.1,len*rtf*2.2)&&len*rtf<1.6)a.busy=cut(a.n,false)}
  if(!a.sp&&len>3){a.at=a.n-SR;a.vo=0}}
async function cut(to,fin){const a=A,from=a.at,x=cat(a.c,from,to);try{if(fin){a.at=to;a.sp=false;a.vo=0}a.pt=a.n;const P=await probs(x),L=words(P,from/SR,PS.length);if(A!==a)return;if(fin)PS.push(P);/* 끊은 자리에 걸린 낱말이 두 번 적히지 않게 한다 */const z=a.W.at(-1),k=w=>w.toLowerCase().replace(/[^a-z']/g,'');while(z&&L.length&&L[0].s-z.e<.45&&(k(z.w).endsWith(k(L[0].w))||!k(L[0].w)))L.shift();if(fin){a.W.push(...L);postMessage({t:'fin',s:join(L)});postMessage({t:'part',s:''})}else if(from===a.at)postMessage({t:'part',s:join(L)})}finally{a.busy=null}}
async function close(){const a=A;while(a.busy)await a.busy;if(a.sp&&a.n-a.at>SR*.25)await cut(a.n,true);const x=cat(a.c,0,a.n);A=null;return{x,L:a.W}}
/* 한 번에 하나씩 */
let Q=Promise.resolve();const J={
  async load(m){ort.env.wasm.numThreads=m.th;ort.env.wasm.wasmPaths=m.base+'asr/';V=m.tokens;BL=V.length-1;ix=null;S=await ort.InferenceSession.create(m.model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});const x=new Float32Array(SR*4);for(let i=0;i<x.length;i++)x[i]=(Math.random()-.5)*.02;await probs(x);const t0=performance.now();await probs(x);rtf=(performance.now()-t0)/4000;return{rtf}},
  async close(){if(!A)return{x:new Float32Array(0),W:[],m:null,s:''};const{x,L}=await close(),m=measure(x,L);return{x,W:L,m,s:join(L)}},
  /* 통째로 적기 */
  async read(m){const P=await probs(m.x),L=words(P);PS=[P];return{W:L,m:measure(m.x,L),s:join(L)}},
  /* 정해진 문장을 읽은 것: 들린 말, 낱말마다 맞은 정도, 높낮이 */
  async match(m){const P=await probs(m.x),L=words(P),f=force(P,m.ws),T=track(m.x);return{s:join(L),H:L,W:f.W,f0:T.f0,db:T.db,th:T.th}},
  /* 낱말마다 그 자리만 잘라 앞뒤 말 없이 듣는다. 문장 속에서는 귀가 문맥으로 고쳐 듣기 때문이다 */
  async slices(m){const o=[],g0=gen;for(const [a,b,ws] of m.L){/* 새로 말하기 시작하면 그만둔다 */if(gen!==g0)break;const s=Math.max(0,a*SR|0),e=Math.min(m.x.length,b*SR|0);if(e-s<800){o.push(null);continue}const y=new Float32Array(e-s+4800);y.set(m.x.subarray(s,e),2400);const P=await probs(y);o.push(ws.map(w=>force(P,[w]).sc))}return o},
  /* 그 자리의 소리에 가장 잘 맞는 낱말을 고르도록, 후보마다 점수를 준다. 맨 앞은 아무 제한이 없을 때의 점수 */
  async spell(m){return m.L.map(([g,a,b,C])=>{const P=PS[g];if(!P)return null;a=Math.max(0,a);b=Math.min(P.n,b);if(b-a<1||b-a>60)return null;const q={lp:P.lp.subarray(a*P.v,b*P.v),n:b-a,v:P.v};let t=0;for(let i=a;i<b;i++){let z=-1e9;for(let j=0;j<P.v;j++)if(P.lp[i*P.v+j]>z)z=P.lp[i*P.v+j];t+=z}return[t,...C.map(w=>force(q,[w]).sc)]})},
  /* 두 낱말 가운데 어느 쪽인가 */
  async pick(m){const P=await probs(m.x);return{sc:m.ws.map(w=>force(P,[w]).sc),s:join(words(P))}}};
onmessage=e=>{const m=e.data;if(m.t==='open'){gen++;A=fresh();PS=[];return}if(m.t==='pcm'){if(A&&S)feed(m.x);return}Q=Q.then(()=>J[m.t](m)).then(r=>postMessage({id:m.id,r},r.x?[r.x.buffer]:[]),x=>postMessage({id:m.id,err:String(x?.message||x)}))};
