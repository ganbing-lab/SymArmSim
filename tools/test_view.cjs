// Offline smoke test of the embedded renderer and kinematics (Node.js, no browser).
const fs = require('node:fs');
const assert = require('node:assert/strict');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname,'../Arm-Sim.html'),'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
new Function(script); // Check the complete script, including event handlers, for syntax errors.
const core = script.substring(0,script.indexOf('const $='));
new Function('assert', core + `
  forward();
  const base = links.map(l=>l.p);
  for(let joint=1;joint<=7;joint++){
    q.fill(0); q[joint]=33; forward();
    for(let j=0;j<=joint;j++) assert.deepEqual(links[j].p,base[j]);
    assert.ok(Math.abs(links[joint].R[0][0]+links[joint].R[1][1]+links[joint].R[2][2]-1-2*Math.cos(33*rad))<1e-8);
    for(let j=joint+1;j<links.length;j++){
      const dist=(a,b)=>Math.hypot(...sub(a,b));
      assert.ok(Math.abs(dist(links[j].p,links[joint].p)-dist(base[j],base[joint]))<1e-6);
    }
  }
  q.fill(0);
  for(const mode of [false,true])for(const focus of [false,true]){
    proxy=mode;detail=focus;
    const buf=new Uint8ClampedArray(640*480*4);
    assert.ok(render(640,480,buf)>0);
    assert.ok(buf.filter((p,i)=>i%4===3&&p>0).length>3000);
  }
  console.log('Viewer: 7 joint motions and 4 views passed');
`)(assert);
