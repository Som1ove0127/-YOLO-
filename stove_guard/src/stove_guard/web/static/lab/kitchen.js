import * as T from './three.js';

const v = (x,y,z) => new T.Vector3(x,y,z);
const clamp = T.MathUtils.clamp;
const ease = a => a*a*(3-2*a);
const byId = id => document.getElementById('lab-'+id);
const poses = {
  free: [[1.46,2.28,2.82],[.076,1.155,-.26]],
  above: [[.14,4.0,.78],[.14,1.05,-.23]],
  wide: [[2.98,2.83,4.86],[0,1.04,-.04]]
};

// All vertices of the cook are exported in one forward-facing coordinate frame.
// Make a joint at each pivot while preserving the original standing pose.
function attachCook(model) {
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
    const shoulder = v(side*.185,1.365,-.023), elbow = v(side*.25,1.14,-.10);
    const thigh = joint('thigh'+suffix,cook,hip,v(0,0,0));
    const calf = joint('calf'+suffix,thigh,knee,hip);
    const shoe = joint('shoe'+suffix,calf,ankle,knee);
    const arm = joint('arm'+suffix,torso,shoulder,v(0,.86,0));
    const forearm = joint('forearm'+suffix,arm,elbow,shoulder);
    limbs.push({side,thigh,calf,shoe,arm,forearm});
  }
  return (distance, heading, stride, gait) => {
    cook.visible = distance < .999;
    if (!cook.visible) return;
    cook.position.set(-.55-3.7*distance, -.003 + .026*gait*Math.sin(stride)**2, .48+1.54*distance);
    cook.rotation.y = heading;
    torso.rotation.z = .024*Math.sin(stride)*gait;
    for (const {side,thigh,calf,shoe,arm,forearm} of limbs) {
      const swing = side * Math.sin(stride) * gait;
      const bend = (.12 + .53*Math.max(0,side*Math.cos(stride))) * gait;
      thigh.rotation.x = .40*swing+.48*bend;
      calf.rotation.x = -bend;
      shoe.rotation.x = -thigh.rotation.x+bend;
      arm.rotation.x = -.29*swing-.26*gait;
      forearm.rotation.x = -1.31*gait-.12*swing;
    }
  };
}

function gas(scene) {
  const burner = new T.Group();
  burner.position.set(-.11,1.081,-.17);
  scene.add(burner);
  const n = 35;
  const outer = new T.InstancedMesh(new T.ConeGeometry(.014,1,10),
    new T.MeshBasicMaterial({color:0x165cff,transparent:true,opacity:.8,depthWrite:false,toneMapped:false}),n);
  const inner = new T.InstancedMesh(new T.ConeGeometry(.008,1,8),
    new T.MeshBasicMaterial({color:0x70ecff,toneMapped:false}),n);
  const light = new T.PointLight(0x2682ff,.05,.38,1.7);
  light.position.y=.038;
  burner.add(outer,inner,light);
  const dummy=new T.Object3D();
  return (heat,time) => {
    burner.visible = heat>0;
    if (!heat) return;
    light.intensity=.04*heat;
    for (let i=0;i<n;i++) {
      const a=i*Math.PI*2/n, x=Math.cos(a), z=Math.sin(a);
      const h=(.023+.024*heat)*(1+.11*Math.sin(a*9+time*10)+.10*Math.cos(a*13-time*7));
      const radius=.12+heat*.009;
      dummy.position.set(radius*x,h/2,radius*z);
      dummy.rotation.set(.23*z,0,-.23*x);
      dummy.scale.set(.78+heat*.11,h,.78+heat*.11);
      dummy.updateMatrix();
      outer.setMatrixAt(i,dummy.matrix);
      dummy.scale.y=h*.68;
      dummy.position.set((radius+.003)*x,h*.34,(radius+.003)*z);
      dummy.updateMatrix();
      inner.setMatrixAt(i,dummy.matrix);
    }
    outer.instanceMatrix.needsUpdate = inner.instanceMatrix.needsUpdate = true;
  };
}

// A warm window pattern in room coordinates. It stays fixed as the camera moves.
// Indirect light falls off at the counter/wall junction and around the cabinets.
function windowLight(material) {
  material.onBeforeCompile=shader=>{
    shader.vertexShader='varying vec3 roomPosition;\n'+shader.vertexShader.replace(
      '#include <begin_vertex>', '#include <begin_vertex>\nroomPosition=(modelMatrix*vec4(position,1.)).xyz;');
    shader.fragmentShader='varying vec3 roomPosition;\n'+shader.fragmentShader.replace(
      '#include <opaque_fragment>', `
        float stripe = dot(roomPosition,vec3(1.0,.62,.24));
        float pane = abs(fract((stripe+.23)*.95)-.5);
        float lightBand = smoothstep(.035,.125,pane);
        float window = smoothstep(-.45,.4,stripe)*(1.-smoothstep(2.05,2.66,stripe));
        float junction = min(abs(roomPosition.z+1.115),abs(roomPosition.y-1.01));
        float wall = smoothstep(.82,1.08,-roomPosition.z);
        float shadow = .2*wall*(1.-smoothstep(.015,.25,junction));
        outgoingLight*=mix(vec3(.71,.75,.79),vec3(1.1,1.035,.95),lightBand*window)*(1.-shadow);
        #include <opaque_fragment>
      `);
  };
}

export async function kitchen({reduced, failed}) {
  const canvas=byId('canvas'), root=byId('world');
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'});
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.13;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate=false;
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(28,1,.025,34);
  scene.background=new T.Color(0xdadace);
  const controls=new T.OrbitControls(camera,canvas);
  controls.enablePan=false;
  controls.minPolarAngle=.09;
  controls.maxPolarAngle=1.49;
  controls.minAzimuthAngle=-1.17;
  controls.maxAzimuthAngle=1.17;
  controls.minDistance=1.42;
  controls.maxDistance=7.9;
  controls.rotateSpeed=.58;
  controls.zoomSpeed=.75;
  const sun=new T.DirectionalLight(0xffe6bd,2.15);
  sun.position.set(-2.65,4.2,3.1);
  sun.target.position.set(0,1,-.25);
  sun.castShadow=true;
  sun.shadow.mapSize.set(1536,1536);
  Object.assign(sun.shadow.camera,{left:-3.45,right:3.45,top:2.8,bottom:-2.8,near:.1,far:11});
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias=-.00032;
  sun.shadow.normalBias=.005;
  sun.shadow.radius=2;
  scene.add(sun,sun.target,new T.HemisphereLight(0xfffaf1,0xb1ac9f,1.15));
  const pmrem=new T.PMREMGenerator(renderer), room=new T.RoomEnvironment();
  const environment=pmrem.fromScene(room,.04);
  scene.environment=environment.texture;
  scene.environmentIntensity=.48;
  room.dispose();
  pmrem.dispose();
  const {scene:model}=await new T.GLTFLoader().loadAsync(document.getElementById('lab').dataset.model);
  model.traverse(o=>{
    if (!o.isMesh) return;
    o.castShadow=o.receiveShadow=true;
    const m=o.material;
    if (['Warm porcelain','Honed light stone','Sage cabinet lacquer','Brushed stainless steel',
         'Oak floor','Black ceramic hob','Paprika'].includes(m.name)) windowLight(m);
    if (m.name==='Sage cabinet lacquer') m.color.setRGB(.125,.23,.19);
    if (m.name==='Honed light stone') m.color.setRGB(.64,.62,.55);
    if (m.name==='Brushed stainless steel') m.roughness=.30;
    if (m.name==='Warm porcelain' || m.name==='Canvas apron') m.side=T.DoubleSide;
  });
  scene.add(model);
  const cook=attachCook(model), animateGas=gas(scene);
  const pot=model.getObjectByName('pot');
  // Soft contact directly under the pan, in addition to the directional shadows.
  const mat=document.createElement('canvas');mat.width=mat.height=128;
  const ctx=mat.getContext('2d'), gradient=ctx.createRadialGradient(64,64,0,64,64,64);
  gradient.addColorStop(0,'rgba(12,10,6,.7)');gradient.addColorStop(.62,'rgba(14,10,8,.3)');
  gradient.addColorStop(1,'rgba(14,10,8,0)');
  ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128);
  const contact=new T.Mesh(new T.PlaneGeometry(.69,.69),
    new T.MeshBasicMaterial({map:new T.CanvasTexture(mat),transparent:true,depthWrite:false}));
  contact.rotation.x=-Math.PI/2;
  scene.add(contact);
  let dirty=true,view='free',transition=null,frame=0,lastDraw=-Infinity,flameTime=0;
  let pan=0, travel=0, prior=null, pos={person:true,heat:2,pot:true};
  let personMotion=null,panMotion=null;
  const isNarrow=()=>root.clientWidth/root.clientHeight<1.27;
  function viewpoint(which, animate=true) {
    view=which;
    const [eye,center]=poses[view];
    const nextTarget=v(...center),nextCamera=v(...eye);
    if (isNarrow()) nextCamera.sub(nextTarget).multiplyScalar(view==='wide'?1.24:1.17).add(nextTarget);
    if (animate && !reduced()) {
      transition={time:performance.now(),start:camera.position.clone(),from:controls.target.clone(),nextTarget,nextCamera};
    } else {
      transition=null;camera.position.copy(nextCamera);controls.target.copy(nextTarget);controls.update();
    }
    root.querySelectorAll('[data-view]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.view===view)));
    requestDraw();
  }
  function zoom(amount) {
    transition=null;
    camera.position.sub(controls.target).multiplyScalar(amount).add(controls.target);
    controls.update();requestDraw();
  }
  function resize() {
    const width=root.clientWidth,height=root.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.6,1700/width));
    renderer.setSize(width,height,false);
    camera.aspect=width/height;
    camera.updateProjectionMatrix();
    requestDraw();
  }
  let wasNarrow=isNarrow();
  const resizeObserver=new ResizeObserver(()=>{
    resize();
    if (wasNarrow!==isNarrow()) {wasNarrow=isNarrow();viewpoint(view,false);}
  });
  resizeObserver.observe(root);
  controls.addEventListener('start',()=>{transition=null;});
  controls.addEventListener('change',requestDraw);
  canvas.addEventListener('keydown',e=>{
    if (!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','+','=','-','Home'].includes(e.key)) return;
    e.preventDefault();transition=null;
    if (e.key==='Home') return viewpoint(view);
    if (['+','=','-'].includes(e.key)) return zoom(e.key==='-'?1.14:.87);
    const a=controls.getAzimuthalAngle()+({ArrowLeft:-.12,ArrowRight:.12}[e.key]||0);
    const b=controls.getPolarAngle()+({ArrowUp:-.1,ArrowDown:.1}[e.key]||0);
    camera.position.setFromSphericalCoords(controls.getDistance(),b,a).add(controls.target);
    controls.update();
  });
  root.querySelectorAll('[data-view]').forEach(el=>el.onclick=()=>viewpoint(el.dataset.view));
  byId('home').onclick=()=>viewpoint(view);
  byId('in').onclick=()=>zoom(.8);
  byId('out').onclick=()=>zoom(1.25);
  byId('tags').onchange=requestDraw;
  const paths=byId('lines').querySelectorAll('path'),dots=byId('lines').querySelectorAll('circle');
  const tags=[byId('pan'),byId('burner')];
  function label(i,point,show) {
    const tag=tags[i],line=paths[i];
    point.project(camera);
    const w=root.clientWidth,h=root.clientHeight, x=(point.x+1)*w/2, y=(1-point.y)*h/2;
    tag.hidden=!show || !byId('tags').checked || point.z>1 || x<4 || x>w-4 || y<4 || y>h-4;
    dots[i].style.display=tag.hidden?'none':'';
    if (tag.hidden) {line.setAttribute('d','');return;}
    dots[i].setAttribute('cx',x);dots[i].setAttribute('cy',y);
    const side=i===0?1:-1, tw=tag.offsetWidth;
    const left=clamp(x+side*w*.12-(i?tw:0),8,w-tw-8);
    const top=clamp(y+side*-h*.155-18,58,h-87);
    tag.style.transform='translate('+Math.round(left)+'px,'+Math.round(top)+'px)';
    const anchor=left+(i?tw:0),middle=top+tag.offsetHeight/2;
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
    if (!dirty && !transition && !personMotion && !panMotion && now-lastDraw<40) {
      frame=requestAnimationFrame(draw);return;
    }
    dirty=false;lastDraw=now;
    if (transition) {
      const a=ease(clamp((now-transition.time)/450,0,1));
      camera.position.lerpVectors(transition.start,transition.nextCamera,a);
      controls.target.lerpVectors(transition.from,transition.nextTarget,a);
      controls.update();
      if (a>=1) transition=null;
    }
    let gait=0,heading=-.595;
    if(personMotion) {
      const t=clamp(((personMotion.hold ?? now)-personMotion.time)/personMotion.duration,0,1);
      const leaving=!pos.person;
      const amount=leaving?clamp((t-.16)/.84,0,1):clamp(t/.84,0,1);
      travel=T.MathUtils.lerp(personMotion.start,leaving?1:0,amount);
      const turn=leaving?ease(clamp(t/.16,0,1)):ease(clamp((1-t)/.16,0,1));
      heading=T.MathUtils.lerp(-.595,leaving?1.97:-1.176,turn);
      gait=turn;
      if (t===1) personMotion=null;
      renderer.shadowMap.needsUpdate=true;
    }
    if(panMotion) {
      const t=clamp(((panMotion.hold ?? now)-panMotion.time)/panMotion.duration,0,1);
      pan=T.MathUtils.lerp(panMotion.start,pos.pot?0:1,ease(t));
      if (t===1) panMotion=null;
      renderer.shadowMap.needsUpdate=true;
    }
    cook(travel,heading,travel*Math.PI*8,gait);
    pot.position.set(-.11+pan*.65,1.156+Math.sin(pan*Math.PI)*.24,-.17);
    contact.position.set(pot.position.x,1.037,-.17);
    contact.material.opacity=1-Math.sin(pan*Math.PI)*.84;
    if (move) flameTime=now*.001;
    animateGas(pos.heat,flameTime);
    renderer.render(scene,camera);
    label(0,pot.position.clone().add(v(.12,.17,.17)),pos.pot);
    label(1,v(-.11,1.103,-.03),!!pos.heat);
    const moving = [personMotion, panMotion].some(motion=>motion && motion.hold==null);
    if ((move && pos.heat || transition || moving) && !frame) frame=requestAnimationFrame(draw);
  }
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();failed('三维画面已中断，请刷新页面恢复');});
  document.addEventListener('visibilitychange',()=>{if (!document.hidden) requestDraw();});
  window.addEventListener('pageshow',requestDraw);
  window.addEventListener('pagehide',e=>{
    if (e.persisted) return;
    resizeObserver.disconnect();controls.dispose();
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
      if (pos.playing && !next.playing) motion.hold=time;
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
