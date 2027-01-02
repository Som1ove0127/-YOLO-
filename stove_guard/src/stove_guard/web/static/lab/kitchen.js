import * as T from './three.js';

const v = (x,y,z) => new T.Vector3(x,y,z);
const clamp = T.MathUtils.clamp;
const ease = a => a*a*(3-2*a);
const byId = id => document.getElementById('lab-'+id);
const poses = {
  free: [[1.19,1.89,2.04],[.012,1.198,-.185]],
  close: [[.414,1.255,.618],[-.053,1.046,-.225]],
  above: [[.095,2.9,.20],[.065,.94,-.194]],
  wide: [[1.67,1.89,3.15],[0,1.107,-.12]]
};

// Walk along a circular turn into the aisle, then straight away from the
// hob. Arc length sets stride and heading for both directions of travel.
const bendRadius=1.45, bendAngle=1.25, walkLength=4.21;
const aisleAngle=distance=>Math.max(0,bendAngle-distance*walkLength/bendRadius);

// All vertices of the cook are exported in one forward-facing coordinate frame.
// Make a joint at each pivot while preserving the original standing pose.
function attachCook(model, shadow) {
  const cook = new T.Group();
  model.add(cook);
  const limbs = [];
  function joint(name, parent, pivot, base) {
    const mesh = model.getObjectByName(name);
    const node = new T.Group();
    parent.add(node);
    node.position.copy(pivot).sub(base);
    node.add(mesh);
    mesh.position.sub(pivot);
    return node;
  }
  const torso = joint('body',cook,v(0,.86,0),v(0,0,0));
  for (const side of [-1,1]) {
    const suffix = side < 0 ? 'L' : 'R';
    const hip = v(side*.095,.87,0), knee = v(side*.11,.49,-.018), ankle = v(side*.12,.115,0);
    const shoulder = v(side*.171,1.342,-.043), elbow = v(side*.227,1.13,-.095);
    const thigh = joint('thigh'+suffix,cook,hip,v(0,0,0));
    const calf = joint('calf'+suffix,thigh,knee,hip);
    const shoe = joint('shoe'+suffix,calf,ankle,knee);
    const arm = joint('arm'+suffix,torso,shoulder,v(0,.86,0));
    const forearm = joint('forearm'+suffix,arm,elbow,shoulder);
    const footprint=shadow.clone();
    footprint.material=shadow.material.clone();
    footprint.scale.set(.57,1,1);
    model.add(footprint);
    limbs.push({side,thigh,calf,shoe,arm,forearm,footprint,ankle});
  }
  return (distance, heading, stride, gait) => {
    cook.visible = distance < .999;
    for (const limb of limbs) limb.footprint.visible=cook.visible;
    if (!cook.visible) return;
    const angle=aisleAngle(distance);
    const straight=Math.max(0,distance*walkLength-bendRadius*bendAngle);
    cook.position.set(-.435-bendRadius*(Math.cos(angle)-Math.cos(bendAngle)),0,
      .347+bendRadius*(Math.sin(bendAngle)-Math.sin(angle))+straight);
    cook.rotation.y = heading;
    torso.rotation.z = .024*Math.sin(stride)*gait;
    for (const {side,thigh,calf,shoe,arm,forearm} of limbs) {
      const swing = side * Math.sin(stride) * gait;
      const bend = (.12 + .53*Math.max(0,side*Math.cos(stride))) * gait;
      thigh.rotation.x = .40*swing+.48*bend;
      calf.rotation.x = -bend;
      shoe.rotation.x = -thigh.rotation.x+bend;
      arm.rotation.x = -.28*swing-.25*gait;
      arm.rotation.z=.082*side*gait;
      forearm.rotation.y = -.405*side*gait;
      forearm.rotation.x = -.93*gait-.12*swing;
    }
    // The shoe is kept horizontal. Set the pelvis height from the lower sole,
    // then place both contact shadows on the floor, even during a turn.
    let base=Infinity;
    for(const {shoe,footprint,ankle} of limbs) {
      const sole=shoe.localToWorld(v(0,-ankle.y,-.049));
      base=Math.min(base,sole.y);
      footprint.position.copy(sole);
      footprint.rotation.set(-Math.PI/2,heading,0,'YXZ');
    }
    cook.position.y-=base;
    for(const {footprint} of limbs) {
      footprint.material.opacity=.82*Math.exp(-19*(footprint.position.y-base));
      footprint.position.y=.0013;
    }
  };
}

// Both rows of gas ports share a draw call per row. The translucent blue mantle
// surrounds a narrow cyan reaction zone. Its tip bends independently at each port.
function gas(scene) {
  const burner=new T.Group();
  burner.position.set(-.11,.944,-.248);
  scene.add(burner);
  const light=new T.PointLight(0x327bff,0,.29,1.6);
  light.position.y=.021;
  burner.add(light);
  const uniforms={clock:{value:0},strength:{value:0}};
  const material=new T.ShaderMaterial({
    uniforms,transparent:true,depthWrite:false,blending:T.AdditiveBlending,side:T.DoubleSide,
    vertexShader:`
      uniform float clock,strength;
      varying vec2 flameUV;
      void main(){
        flameUV=uv;
        float a=float(gl_InstanceID)*2.399;
        float wave=sin(clock*9.+a)+.54*cos(clock*13.+a*2.);
        vec3 p=position;
        p.y+=.5;
        p.xz*=1.+.33*sin(uv.y*3.);
        p.x+=uv.y*uv.y*wave*.38;
        p.z+=uv.y*(.55+strength*.31);
        p.y*= (.48+strength*.34)*(1.+wave*.085);
        gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(p,1.);
      }`,
    fragmentShader:`
      varying vec2 flameUV;
      void main(){
        float h=flameUV.y;
        float hot=1.-smoothstep(.06,.59,h);
        vec3 c=mix(vec3(.022,.105,1.),vec3(.075,.68,1.),hot);
        gl_FragColor=vec4(c,(.58+.30*hot)*(1.-smoothstep(.54,1.,h)));
      }`
  });
  for(const [count,radius,width,height] of [[36,.065,.005,.039],[18,.029,.004,.027]]) {
    const row=new T.InstancedMesh(new T.ConeGeometry(1,1,8,6,true),material,count);
    const dummy=new T.Object3D();
    for(let j=0;j<count;j++){
      const a=j*Math.PI*2/count;
      dummy.position.set(radius*Math.sin(a),0,radius*Math.cos(a));
      dummy.rotation.y=a;dummy.scale.set(width,height,width);dummy.updateMatrix();
      row.setMatrixAt(j,dummy.matrix);
    }
    burner.add(row);
  }
  // A translucent mantle blends the individual jets without a fullscreen blur.
  const halo=new T.Mesh(new T.ConeGeometry(.08,.044,48,1,true),
    new T.ShaderMaterial({
      transparent:true,depthWrite:false,blending:T.AdditiveBlending,side:T.DoubleSide,
      uniforms:{power:{value:0}},
      vertexShader:`varying vec2 tc;void main(){tc=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader:`uniform float power;varying vec2 tc;
        void main(){gl_FragColor=vec4(.01,.13,1.,power*smoothstep(0.,.25,tc.y)*(1.-tc.y));}`
    }));
  halo.position.y=.024;
  burner.add(halo);
  return (heat,time)=>{
    burner.visible=heat>0;
    light.intensity=heat*.014;
    halo.material.uniforms.power.value=.091*heat;
    halo.scale.set(.91+.05*heat,1.,.91+.05*heat);
    uniforms.clock.value=time;
    uniforms.strength.value=heat;
  };
}

// Small-scale detail is generated in local metres so cloth, timber and stone
// keep their grain while the camera moves. The window pattern stays in the room.
function daylight(material) {
  const name=material.name;
  if(['weave','linen','leather','herb'].includes(name)) material.side=T.DoubleSide;
  if(name==='light') material.emissive.setHex(0xffebc9).multiplyScalar(1.7);
  const grain={
    daylight:`
      vec2 leaf=vec2(localP.z*2.,localP.y*2.);
      float hedge=grainNoise(leaf*3.)*.77+.23*grainNoise(leaf*10.);
      float sky=smoothstep(1.16,2.04,localP.y+.66*(hedge-.5));
      result=mix(vec3(.38,.56,.25)+hedge*vec3(.81,.91,.72),vec3(2.1,2.8,3.2),sky);
    `,
    stone:`
      float marble=grainNoise(s.xy*4.+grainNoise(s.xy*10.)*.47);
      float vein=1.-smoothstep(.003,.034,abs(.42-marble));
      result*=.97-.13*vein+.075*(grainNoise(s.xy*285.)-.5);
      float foot=min(length(s.xy-vec2(-.832,-.393))-.068,length(s.xy-vec2(1.443,-.476))-.092);
      foot=min(foot,min(length(s.xy-vec2(.98,-.542))-.04,length(s.xy-vec2(1.106,-.551))-.049));
      foot=min(foot,min(length(s.xy-vec2(-.41,-.55))-.055,length(s.xy-vec2(-.545,-.557))-.057));
      foot=min(foot,length(s.xy-vec2(-.691,-.558))-.064);
      foot=min(foot,length(max(abs(s.xy-vec2(.085,-.245))-vec2(.41,.238),vec2(0.))));
      foot=min(foot,length(max(abs(s.xy-vec2(.803,-.21))-vec2(.224,.154),vec2(0.)))-.01);
      result*=1.-.46*exp(-28.*max(0.,foot));
    `,
    timber:`
      vec2 cut=vec2(s.x,s.y+s.z*.48);
      float bend=grainNoise(cut*vec2(3.,12.))+.32*grainNoise(cut*vec2(11.,37.));
      float rings=sin(510.*cut.y+12.*bend);
      result*=.78+.26*bend+.10*rings+.12*grainNoise(cut*vec2(30.,490.));
      if(localP.y<.05) result*=.40+.52*smoothstep(.00,.45,localP.z);
      if(abs(localP.y-.926)<.005){
        float fruit=min(length(s.xy-vec2(.688,-.201)),length(s.xy-vec2(.787,-.242)));
        fruit=min(fruit,min(length(s.xy-vec2(.735,-.293)),length(s.xy-vec2(.862,-.316))));
        result*=.37+.63*smoothstep(.005,.064,fruit);
      }
    `,
    cloth:`
      float yarn=grainNoise(vec2(localP.x+.45*localP.z,localP.y-localP.z)*510.);
      result*=.87+.22*yarn;
    `,
    steel:`
      result*=.92+.13*grainNoise(vec2(localP.x*22.,(localP.y+localP.z)*610.));
    `,
    enamel:`
      result*=mix(vec3(.56,.32,.24),vec3(1.08,1.02,.98),smoothstep(.0,.116,localP.y));
      result*=.96+.065*grainNoise(localP.xy*710.+localP.z*300.);
    `
  };
  const key=({ash:'timber',walnut:'timber',denim:'cloth',linen:'cloth',weave:'cloth'})[name]||name;
  material.customProgramCacheKey=()=>key in grain?key:'plain';
  material.onBeforeCompile=shader=>{
    shader.vertexShader='varying vec3 worldP,localP;\n'+shader.vertexShader.replace(
      '#include <begin_vertex>','#include <begin_vertex>\nworldP=(modelMatrix*vec4(position,1.)).xyz;localP=position;');
    shader.fragmentShader=`
      varying vec3 worldP,localP;
      float grainHash(vec2 p){
        vec3 q=fract(p.xyx*vec3(.1031,.11369,.13787));
        q+=dot(q,q.yzx+19.19);return fract((q.x+q.y)*q.z);
      }
      float grainNoise(vec2 p){
        vec2 i=floor(p), f=fract(p);
        f=f*f*(3.-2.*f);
        return mix(mix(grainHash(i),grainHash(i+vec2(1.,0.)),f.x),
                   mix(grainHash(i+vec2(0.,1.)),grainHash(i+vec2(1.)),f.x),f.y);
      }
    `+shader.fragmentShader.replace('#include <opaque_fragment>',`
        vec3 s=localP.xzy;
        vec3 result=outgoingLight;
        ${grain[key]||''}
        vec3 p=worldP;
        float pane=p.x+.54*p.y+.82*p.z-.08;
        float across=p.y+.48*p.z-.13*p.x;
        float side=smoothstep(-.88,.10,pane)*(1.-smoothstep(1.67,2.37,pane));
        float sun=side*smoothstep(.018,.081,abs(fract((pane+.18)*1.48)-.5));
        sun*=smoothstep(.015,.068,abs(across-.903));
        float seam=abs(p.z+.692);
        float ao=.34*exp(-13.*(seam+abs(p.y-.904)))+.31*exp(-8.*(seam+abs(p.y-1.577)));
        result*=mix(vec3(.59,.615,.68),vec3(1.19,1.08,.96),sun)*(1.-ao);
        result+=vec3(.33,.19,.084)*exp(-8.*abs(p.y-1.57))*smoothstep(.45,.69,-p.z);
        outgoingLight=result;
        #include <opaque_fragment>
      `);
  };
}

export async function kitchen({reduced, failed}) {
  const canvas=byId('canvas'), root=byId('world');
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'high-performance'});
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.13;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate=false;
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(35,1,.025,24);
  scene.background=new T.Color(0xdadace);
  // OrbitControls receives integer-pixel input, often less than one change per
  // display frame. Keep its exact destination separate from the rendered eye.
  const orbit=camera.clone();
  const controls=new T.OrbitControls(orbit,canvas);
  controls.enablePan=false;
  controls.minPolarAngle=.09;
  controls.maxPolarAngle=1.49;
  controls.minAzimuthAngle=-1.17;
  controls.maxAzimuthAngle=1.17;
  controls.minDistance=.58;
  controls.maxDistance=4.4;
  controls.rotateSpeed=.58;
  controls.zoomSpeed=.75;
  const sun=new T.DirectionalLight(0xffe6bd,2.04);
  sun.position.set(-1.93,4.18,2.9);
  sun.target.position.set(0,1,-.25);
  sun.castShadow=true;
  sun.shadow.mapSize.set(2048,2048);
  Object.assign(sun.shadow.camera,{left:-2.37,right:2.37,top:2.06,bottom:-2.06,near:.1,far:11});
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias=-.00032;
  sun.shadow.normalBias=.005;
  sun.shadow.radius=2;
  scene.add(sun,sun.target,new T.HemisphereLight(0xfffaf1,0xb1ac9f,1.03));
  const pmrem=new T.PMREMGenerator(renderer), room=new T.RoomEnvironment();
  const environment=pmrem.fromScene(room,.04);
  scene.environment=environment.texture;
  scene.environmentIntensity=.48;
  room.dispose();
  pmrem.dispose();
  const {scene:model}=await new T.GLTFLoader().loadAsync(document.getElementById('lab').dataset.model);
  const treated=new Set();
  model.traverse(o=>{
    if (!o.isMesh) return;
    o.castShadow=o.receiveShadow=true;
    if(!treated.has(o.material)) {
      daylight(o.material);
      treated.add(o.material);
    }
  });
  scene.add(model);
  const animateGas=gas(scene);
  const dial=model.getObjectByName('dial');
  dial.position.set(.047,0,-.066);
  const pot=model.getObjectByName('pot');
  // Soft contact directly under the pan, in addition to the directional shadows.
  const mat=document.createElement('canvas');mat.width=mat.height=128;
  const ctx=mat.getContext('2d'), gradient=ctx.createRadialGradient(64,64,0,64,64,64);
  gradient.addColorStop(0,'rgba(12,10,6,.7)');gradient.addColorStop(.62,'rgba(14,10,8,.3)');
  gradient.addColorStop(1,'rgba(14,10,8,0)');
  ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128);
  const contact=new T.Mesh(new T.PlaneGeometry(.40,.40),
    new T.MeshBasicMaterial({map:new T.CanvasTexture(mat),transparent:true,depthWrite:false}));
  contact.rotation.x=-Math.PI/2;
  scene.add(contact);
  const cook=attachCook(model,contact);
  let dirty=true,view='free',transition=null,frame=0,lastDraw=-Infinity,flameTime=0;
  let pan=0, travel=0, prior=null, pos={person:true,heat:2,pot:true};
  let personMotion=null,panMotion=null;
  let width=root.clientWidth,height=root.clientHeight,following=false;
  const isNarrow=()=>width/height<1.27;
  function viewpoint(which, animate=true) {
    view=which;
    const [eye,center]=poses[view];
    const nextTarget=v(...center),nextCamera=v(...eye);
    following=false;
    if (isNarrow()) nextCamera.sub(nextTarget).multiplyScalar(view==='wide'?1.24:1.17).add(nextTarget);
    if (animate && !reduced()) {
      transition={time:performance.now(),start:camera.position.clone(),from:controls.target.clone(),nextTarget,nextCamera};
    } else {
      transition=null;orbit.position.copy(nextCamera);controls.target.copy(nextTarget);controls.update();
    }
    root.querySelectorAll('[data-view]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.view===view)));
    requestDraw();
  }
  function zoom(amount) {
    transition=null;
    orbit.position.sub(controls.target).multiplyScalar(amount).add(controls.target);
    controls.update();requestDraw();
  }
  function resize() {
    width=root.clientWidth;height=root.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.6,1700/width));
    renderer.setSize(width,height,false);
    camera.aspect=width/height;
    camera.updateProjectionMatrix();
    orbit.aspect=camera.aspect;
    orbit.updateProjectionMatrix();
    requestDraw();
  }
  let wasNarrow=isNarrow();
  const resizeObserver=new ResizeObserver(()=>{
    resize();
    if (wasNarrow!==isNarrow()) {wasNarrow=isNarrow();viewpoint(view,false);}
  });
  resizeObserver.observe(root);
  let gesture=false;
  controls.addEventListener('start',()=>{transition=null;gesture=true;});
  controls.addEventListener('end',()=>{gesture=false;});
  controls.addEventListener('change',()=>{
    if (gesture) following=true;
    requestDraw();
  });
  canvas.addEventListener('keydown',e=>{
    if (!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','+','=','-','Home'].includes(e.key)) return;
    e.preventDefault();transition=null;
    if (e.key==='Home') return viewpoint(view);
    if (['+','=','-'].includes(e.key)) return zoom(e.key==='-'?1.14:.87);
    const a=controls.getAzimuthalAngle()+({ArrowLeft:-.12,ArrowRight:.12}[e.key]||0);
    const b=controls.getPolarAngle()+({ArrowUp:-.1,ArrowDown:.1}[e.key]||0);
    orbit.position.setFromSphericalCoords(controls.getDistance(),b,a).add(controls.target);
    controls.update();
  });
  root.querySelectorAll('[data-view]').forEach(el=>el.onclick=()=>viewpoint(el.dataset.view));
  byId('home').onclick=()=>viewpoint(view);
  byId('in').onclick=()=>zoom(.8);
  byId('out').onclick=()=>zoom(1.25);
  byId('tags').onchange=requestDraw;
  const paths=byId('lines').querySelectorAll('path'),dots=byId('lines').querySelectorAll('circle');
  const tags=[byId('pan'),byId('burner')];
  const tagSizes=new Map();
  const measureTags=new ResizeObserver(entries=>{
    for (const entry of entries) {
      const box=entry.borderBoxSize[0];
      if (box.inlineSize && box.blockSize) tagSizes.set(entry.target,box);
    }
    requestDraw();
  });
  tags.forEach(tag=>measureTags.observe(tag,{box:'border-box'}));
  const burnerLabel=v(0,0,0);
  function label(i,point,show) {
    const tag=tags[i],line=paths[i];
    point.project(camera);
    const w=width,h=height, x=(point.x+1)*w/2, y=(1-point.y)*h/2;
    const hide=!show || !byId('tags').checked || point.z>1 || x<4 || x>w-4 || y<4 || y>h-4;
    if (tag.hidden!==hide) tag.hidden=hide;
    dots[i].style.display=hide?'none':'';
    if (hide) {line.setAttribute('d','');return;}
    dots[i].setAttribute('r',w<480?3:4);
    dots[i].setAttribute('cx',x);dots[i].setAttribute('cy',y);
    const size=tagSizes.get(tag);
    const side=i===0?1:-1, tw=size?.inlineSize ?? tag.offsetWidth;
    const left=clamp(x+side*w*.12-(i?tw:0),8,w-tw-8);
    const top=clamp(y+side*-h*.155-18,58,h-87);
    tag.style.transform='translate('+Math.round(left)+'px,'+Math.round(top)+'px)';
    const anchor=left+(i?tw:0),middle=top+(size?.blockSize ?? tag.offsetHeight)/2;
    line.setAttribute('d','M'+x+' '+y+' l.1 .1 M'+x+' '+y+' L'+(anchor-side*16)+' '+middle+' H'+anchor);
  }
  function requestDraw() {
    dirty=true;
    if(!frame && !document.hidden) frame=requestAnimationFrame(draw);
  }
  function draw(now) {
    frame=0;
    if (document.hidden || renderer.getContext().isContextLost()) return;
    const move=pos.playing && !reduced();
    if (!dirty && !following && !transition && !personMotion && !panMotion && now-lastDraw<32) {
      frame=requestAnimationFrame(draw);return;
    }
    const dt=clamp(now-lastDraw,1,32);
    const updateTags=dirty || following || !!transition || !!panMotion;
    dirty=false;lastDraw=now;
    if (transition) {
      const a=ease(clamp((now-transition.time)/450,0,1));
      orbit.position.lerpVectors(transition.start,transition.nextCamera,a);
      controls.target.lerpVectors(transition.from,transition.nextTarget,a);
      controls.update();
      if (a>=1) transition=null;
    }
    // Apply the same room boundary to gestures, keyboard and preset changes.
    // Allow clearance below the 3 m wall tops and inside the left window sill.
    const eye=orbit.position;
    const eyeX=clamp(eye.x,-1.78,1.91);
    const eyeY=Math.min(eye.y,2.93);
    if (eyeX!==eye.x || eyeY!==eye.y) {
      eye.set(eyeX,eyeY,eye.z);
      controls.update();
    }
    // A short time-based filter bridges sparse pointer events without adding
    // momentum past the requested pose. Stop at sub-pixel precision.
    if (following && !reduced()) {
      camera.position.lerp(eye,1-Math.exp(-dt/32));
      following=camera.position.distanceTo(eye)>controls.getDistance()*.00009;
    } else following=false;
    if (!following) camera.position.copy(eye);
    camera.lookAt(controls.target);
    let gait=0,heading=-.5;
    if(personMotion) {
      const t=clamp(((personMotion.hold ?? now)-personMotion.time)/personMotion.duration,0,1);
      const leaving=!pos.person;
      const amount=leaving?clamp((t-.16)/.84,0,1):clamp(t/.84,0,1);
      travel=T.MathUtils.lerp(personMotion.start,leaving?1:0,amount);
      const turn=leaving?ease(clamp(t/.16,0,1)):ease(clamp((1-t)/.16,0,1));
      heading=T.MathUtils.lerp(-.5,(leaving?Math.PI:0)-aisleAngle(travel),turn);
      gait=turn;
      if (t===1) personMotion=null;
      if (!personMotion || personMotion.hold==null) renderer.shadowMap.needsUpdate=true;
    }
    if(panMotion) {
      const t=clamp(((panMotion.hold ?? now)-panMotion.time)/panMotion.duration,0,1);
      pan=T.MathUtils.lerp(panMotion.start,pos.pot?0:1,ease(t));
      if (t===1) panMotion=null;
      if (!panMotion || panMotion.hold==null) renderer.shadowMap.needsUpdate=true;
    }
    if (renderer.shadowMap.needsUpdate)
      cook(travel,heading,travel*Math.PI*7,gait);
    dial.rotation.y=[0,.72,1.49,2.25][pos.heat];
    pot.position.set(-.11+pan*.39,.985+Math.sin(pan*Math.PI)*.14,-.248);
    contact.position.set(pot.position.x,.919,-.248);
    contact.material.opacity=1-Math.sin(pan*Math.PI)*.84;
    if (move) flameTime=now*.001;
    animateGas(pos.heat,flameTime);
    renderer.render(scene,camera);
    if (updateTags) {
      label(0,pot.position.clone().add(v(.075,.098,.108)),pos.pot);
      // Position the marker just outside the flame, leaving the jets visible
      // even when the operator rotates the scene or uses a narrow display.
      const angle=Math.atan2(camera.position.x-controls.target.x,camera.position.z-controls.target.z)-.98;
      burnerLabel.set(-.11+.114*Math.sin(angle),.943,-.248+.114*Math.cos(angle));
      label(1,burnerLabel,!!pos.heat);
    }
    const moving = [personMotion, panMotion].some(motion=>motion && motion.hold==null);
    if ((move && pos.heat || transition || moving || following) && !frame) frame=requestAnimationFrame(draw);
  }
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();failed('三维画面已中断，请刷新页面恢复');});
  document.addEventListener('visibilitychange',()=>{if (!document.hidden) requestDraw();});
  window.addEventListener('pageshow',requestDraw);
  window.addEventListener('pagehide',e=>{
    if (e.persisted) return;
    resizeObserver.disconnect();measureTags.disconnect();controls.dispose();
    cancelAnimationFrame(frame);
    scene.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});
    environment.dispose();renderer.dispose();
  });
  resize();viewpoint('free',false);
  return function update(next,instant=false) {
    const time=performance.now();
    // Freeze automated motion on pause, even while the user orbits the camera.
    // An explicit manual change while paused can still animate into its new pose.
    for (const motion of [personMotion,panMotion]) {
      if (!motion) continue;
      if (pos.playing && !next.playing) {
        motion.hold=time;
        renderer.shadowMap.needsUpdate=true;
      }
      if (next.playing && motion.hold!=null) {
        motion.time+=time-motion.hold;
        delete motion.hold;
      }
    }
    instant=instant || reduced() || !prior;
    if(instant || next.person!==pos.person) {
      personMotion=instant?null:{start:travel,time,duration:2350/next.speed};
      if (instant) travel=next.person?0:1;
      renderer.shadowMap.needsUpdate=true;
    }
    if(instant || next.pot!==pos.pot) {
      panMotion=instant?null:{start:pan,time,duration:510};
      if (instant) pan=next.pot?0:1;
      renderer.shadowMap.needsUpdate=true;
    }
    pos=next;prior=true;requestDraw();
  };
}
