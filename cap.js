/* 마이크 소리를 0.1초씩 모아 넘긴다 */
registerProcessor('cap',class extends AudioWorkletProcessor{constructor(){super();this.b=new Float32Array(1600);this.n=0}
  process(i){const c=i[0]?.[0];if(c)for(let k=0;k<c.length;k++){this.b[this.n++]=c[k];if(this.n===1600){this.port.postMessage(this.b);this.b=new Float32Array(1600);this.n=0}}return true}});
