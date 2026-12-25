import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { createEmptyModelPack, loadCC0Models, type LoadedModelPack } from './assets';
import { GameAudio } from './audio';
import {
  buildCatenaryGantry,
  buildCloudCluster,
  buildCoinMesh,
  buildDetailedBuilding,
  buildHighBarrier,
  buildInspectorRig,
  buildLowBarrier,
  buildPowerUpMesh,
  buildRunnerRig,
  buildSkyDome,
  buildStylizedTree,
  buildTallBarrier,
  buildTrainMesh,
  createSharedMaterials,
  type InspectorRig,
  type RunnerRig,
  type SharedMaterials,
} from './models';
import {
  BASE_SPEED,
  CHUNK_LENGTH,
  HOVERBOARD_DURATION,
  JETPACK_DURATION,
  LANE_POSITIONS,
  MAGNET_DURATION,
  MULTIPLIER_DURATION,
  ROLL_DURATION,
  SNEAKERS_DURATION,
  activateHoverboard,
  createInitialRunState,
  createSeededRng,
  generatePatternChunk,
  getActiveMultiplier,
  requestJump,
  requestLaneChange,
  requestRoll,
  stepSimulation,
  type CoinEntity,
  type GamePhase,
  type ObstacleEntity,
  type PowerUpEntity,
  type RunState,
  type SimEvent,
} from './rules';
import { createProceduralTextures, type ProceduralTextureSet } from './textures';
import { CinematicVFX } from './vfx';

export interface HudSnapshot {
  phase: GamePhase;
  score: number;
  bestScore: number;
  coins: number;
  distance: number;
  multiplier: number;
  hoverboards: number;
  muted: boolean;
  deathReason: 'crash' | 'caught' | null;
  speedKmh: number;
  powerups: {
    magnet: number;
    sneakers: number;
    jetpack: number;
    multiplier: number;
    hoverboard: number;
  };
  powerupMax: {
    magnet: number;
    sneakers: number;
    jetpack: number;
    multiplier: number;
    hoverboard: number;
  };
}

const BEST_SCORE_STORAGE_KEY = 'rail_rush_best_score_v1';
const SCENERY_SEGMENTS = 7;
const SCENERY_SEG_LEN = 32;

// Scratch objects reused inside render loop (zero GC)
const _mat4 = new THREE.Matrix4();
const _quat = new THREE.Quaternion();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();

function loadBestScore(): number {
  try {
    const raw = window.localStorage.getItem(BEST_SCORE_STORAGE_KEY);
    const n = raw ? Number(raw) : 0;
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
  } catch {
    return 0;
  }
}

function saveBestScore(score: number): void {
  try {
    window.localStorage.setItem(BEST_SCORE_STORAGE_KEY, String(Math.floor(score)));
  } catch {
    // ignore storage errors
  }
}

export class RailRunnerEngine {
  private container: HTMLElement;
  private onHudUpdate: (snap: HudSnapshot) => void;
  private isSoftwareGl: boolean;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private textures: ProceduralTextureSet;
  private mats: SharedMaterials;
  private models: LoadedModelPack = createEmptyModelPack();
  private audio = new GameAudio();
  private runner: RunnerRig;
  private inspector: InspectorRig;
  private keyLight: THREE.DirectionalLight;

  private sceneryGroups: THREE.Group[] = [];
  private clouds: Array<{ group: THREE.Group; speed: number; baseY: number; phase: number }> = [];
  private obstacles: ObstacleEntity[] = [];
  private obstacleMeshes = new Map<number, THREE.Group>();
  private coins: CoinEntity[] = [];
  private coinMeshes = new Map<number, THREE.Group>();
  private powerups: PowerUpEntity[] = [];
  private powerupMeshes = new Map<number, THREE.Group>();

  private vfx: CinematicVFX;
  private lastHeroStepHalf = -999;
  private lastInspStepHalf = -999;
  private slideWakeTimer = 0;
  private hoverTrailTimer = 0;
  private jetTrailTimer = 0;

  private state: RunState;
  private rng = createSeededRng(Date.now() & 0xffffff);
  private nextChunkIndex = 0;
  private farthestChunkZ = 0;

  private cameraShakeTrauma = 0;
  private cameraTime = 0;
  private lastHudPush = 0;
  private lastFrameTime = 0;
  private frameId = 0;
  private isTimeoutFrame = false;
  private disposed = false;
  private animPhase = 0;
  private touchStartX = 0;
  private touchStartY = 0;
  private lastJumpTapTime = 0;

  private resizeObserver: ResizeObserver;
  private envRT: THREE.WebGLRenderTarget;
  private worldRoot = new THREE.Group();
  private eventsBuffer: SimEvent[] = [];

  constructor(container: HTMLElement, onHudUpdate: (snap: HudSnapshot) => void) {
    this.container = container;
    this.onHudUpdate = onHudUpdate;

    // Detect software WebGL (SwiftShader / llvmpipe / WARP) from GPU renderer string
    this.isSoftwareGl = (() => {
      try {
        const probe = document.createElement('canvas');
        const gl = probe.getContext('webgl2');
        if (!gl) return true;
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
        const gpu = String(gl.getParameter(param));
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return true;
      }
    })();

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.88;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = Math.max(320, container.clientWidth || window.innerWidth);
    const height = Math.max(240, container.clientHeight || window.innerHeight);
    this.renderer.setSize(width, height, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.setAttribute('data-testid', 'game-canvas');
    container.appendChild(this.renderer.domElement);

    this.renderer.domElement.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
    });

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf2cfa0);
    this.scene.fog = new THREE.Fog(0xeac798, 52, 170);

    // Studio PBR environment reflections kept balanced so matte scenery stays rich while clearcoat trains gleam!
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.36;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(58, width / height, 0.2, 340);
    this.camera.position.set(-1.55, 3.35, 8.95);
    this.camera.lookAt(-0.1, 1.32, -10.5);

    // Warm golden-hour directional key light + cool sky fill + crisp rim backlight!
    const hemi = new THREE.HemisphereLight(0x6fbbf2, 0x4e3722, 0.48);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xffdca6, 1.65);
    this.keyLight.position.set(-16, 22, 12);
    if (!this.isSoftwareGl) {
      this.keyLight.castShadow = true;
      this.keyLight.shadow.mapSize.set(1024, 1024);
      this.keyLight.shadow.camera.near = 2;
      this.keyLight.shadow.camera.far = 75;
      this.keyLight.shadow.camera.left = -16;
      this.keyLight.shadow.camera.right = 16;
      this.keyLight.shadow.camera.top = 26;
      this.keyLight.shadow.camera.bottom = -18;
      this.keyLight.shadow.bias = -0.0005;
      this.keyLight.shadow.normalBias = 0.025;
    }
    this.scene.add(this.keyLight);

    // Pronounced warm-cool golden rim backlight carving character & train roof silhouettes!
    const rimLight = new THREE.DirectionalLight(0xffd98a, 1.48);
    rimLight.position.set(12, 9.5, -22);
    this.scene.add(rimLight);

    const coolSideRim = new THREE.DirectionalLight(0x76c7ff, 0.52);
    coolSideRim.position.set(-16, 7.5, -14);
    this.scene.add(coolSideRim);

    // Procedural + generated seamless high-res textures & shared materials
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.textures = createProceduralTextures(maxAniso);
    this.mats = createSharedMaterials(this.textures);

    // Sky dome + photorealistic golden-hour cumulus horizon backdrop
    this.scene.add(buildSkyDome(this.textures));
    this.buildClouds();

    // Grounded broad horizon plane extending under tracks & city
    const groundMat = new THREE.MeshStandardMaterial({
      color: 0x998b78,
      roughness: 0.95,
      metalness: 0.0,
    });
    const wideGround = new THREE.Mesh(new THREE.PlaneGeometry(260, 280), groundMat);
    wideGround.rotation.x = -Math.PI / 2;
    wideGround.position.set(0, -0.06, -95);
    wideGround.receiveShadow = true;
    this.scene.add(wideGround);

    // Build initial urban railway corridor segments
    this.buildScenerySegments();
    this.scene.add(this.worldRoot);

    // Build upgraded two-joint articulated runner & inspector rigs
    const castActorShadow = !this.isSoftwareGl;
    this.runner = buildRunnerRig(this.mats, castActorShadow);
    this.scene.add(this.runner.root);

    this.inspector = buildInspectorRig(this.mats, castActorShadow);
    this.scene.add(this.inspector.root);

    // High-detail zero-GC cinematic particle & VFX engine
    this.vfx = new CinematicVFX(this.scene, this.renderer.getPixelRatio());

    // Initialize state (respect ?autostart=1)
    const params = new URLSearchParams(window.location.search);
    const autostart = params.get('autostart') === '1';
    this.state = createInitialRunState(loadBestScore(), autostart ? 'playing' : 'title');
    this.syncBodyState();
    this.resetWorldEntities();

    // Load downloaded CC0 GLB models asynchronously and seamlessly upgrade scene meshes!
    void loadCC0Models(maxAniso, castActorShadow).then((pack) => {
      if (this.disposed || !pack.ready) return;
      this.models = pack;
      this.rebuildScenerySegments();
      this.refreshExistingObstacleMeshes();
    });

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    window.addEventListener('keydown', this.handleKeyDown, { passive: false });
    window.addEventListener('blur', this.handleBlur);
    this.renderer.domElement.addEventListener('touchstart', this.handleTouchStart, { passive: true });
    this.renderer.domElement.addEventListener('touchend', this.handleTouchEnd, { passive: true });

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.pushHudSnapshot(true);
    this.lastFrameTime = performance.now();
    this.scheduleNextFrame();
  }

  private buildClouds(): void {
    const spots: Array<[number, number, number, number]> = [
      [-28, 32, -88, 1.4],
      [18, 36, -110, 1.7],
      [-6, 40, -142, 1.9],
      [34, 29, -76, 1.15],
      [-38, 27, -64, 1.1],
      [6, 30, -96, 1.25],
    ];
    spots.forEach(([x, y, z, s], idx) => {
      const c = buildCloudCluster();
      c.position.set(x, y, z);
      c.scale.setScalar(s);
      this.scene.add(c);
      this.clouds.push({
        group: c,
        speed: 0.65 + (idx % 3) * 0.28,
        baseY: y,
        phase: idx * 1.1,
      });
    });
  }

  private rebuildScenerySegments(): void {
    for (const seg of this.sceneryGroups) {
      this.scene.remove(seg);
    }
    this.sceneryGroups = [];
    this.buildScenerySegments();
  }

  private refreshExistingObstacleMeshes(): void {
    for (const obs of this.obstacles) {
      if (obs.destroyed) continue;
      const old = this.obstacleMeshes.get(obs.id);
      if (old) this.worldRoot.remove(old);
      const next = this.createObstacleMesh(obs);
      next.position.set(LANE_POSITIONS[obs.lane], 0, obs.z);
      this.obstacleMeshes.set(obs.id, next);
      this.worldRoot.add(next);
    }
  }

  private createObstacleMesh(obs: ObstacleEntity): THREE.Group {
    const castShadow = !this.isSoftwareGl;
    if (obs.type === 'low_barrier') {
      return buildLowBarrier(this.mats, castShadow);
    }
    if (obs.type === 'high_barrier') {
      return buildHighBarrier(this.mats, castShadow);
    }
    if (obs.type === 'tall_barrier') {
      return buildTallBarrier(this.mats, castShadow);
    }

    // Photorealistic brushed-steel metro trains with cropped real side elevations, riveted front cab & twin bogies
    if (obs.type === 'train_ramp') {
      return buildTrainMesh(this.mats, obs.livery, true, false, castShadow);
    }
    if (obs.type === 'train_moving') {
      return buildTrainMesh(this.mats, obs.livery, false, true, castShadow);
    }
    return buildTrainMesh(this.mats, obs.livery, false, false, castShadow);
  }

  private buildScenerySegments(): void {
    const ballastMat = new THREE.MeshStandardMaterial({
      color: 0x86837d,
      map: this.textures.ballastMap,
      bumpMap: this.textures.ballastBump,
      bumpScale: 0.08,
      roughness: 0.96,
      metalness: 0.02,
      envMapIntensity: 0.25,
    });
    this.textures.onBallastReady((t) => {
      ballastMat.map = t;
      ballastMat.needsUpdate = true;
    });

    const sleeperGeo = new THREE.BoxGeometry(1.96, 0.1, 0.25);
    const railGeo = new THREE.BoxGeometry(0.11, 0.14, SCENERY_SEG_LEN);
    const curbGeo = new THREE.BoxGeometry(2.1, 0.36, SCENERY_SEG_LEN);
    const wallGeo = new THREE.BoxGeometry(0.65, 2.35, SCENERY_SEG_LEN);
    const wireGeo = new THREE.CylinderGeometry(0.024, 0.024, SCENERY_SEG_LEN, 4);
    wireGeo.rotateX(Math.PI / 2);


    for (let s = 0; s < SCENERY_SEGMENTS; s++) {
      const seg = new THREE.Group();
      seg.position.z = 22 - s * SCENERY_SEG_LEN;

      // High-res gravel ballast trackbed
      const bed = new THREE.Mesh(
        new THREE.PlaneGeometry(10.8, SCENERY_SEG_LEN),
        ballastMat,
      );
      bed.rotation.x = -Math.PI / 2;
      bed.position.y = 0.0;
      bed.receiveShadow = true;
      seg.add(bed);

      // Concrete side walkways & warm brick retaining walls flanking the rail corridor
      [-6.25, 6.25].forEach((cx) => {
        const curb = new THREE.Mesh(curbGeo, this.mats.concrete);
        curb.position.set(cx, 0.16, 0);
        curb.receiveShadow = true;
        seg.add(curb);
      });
      [-8.75, 8.75].forEach((wx) => {
        const wall = new THREE.Mesh(wallGeo, this.mats.brick);
        wall.position.set(wx, 1.16, 0);
        wall.receiveShadow = true;
        seg.add(wall);
        // Stone coping cap along top of brick wall
        const cap = new THREE.Mesh(
          new THREE.BoxGeometry(0.86, 0.22, SCENERY_SEG_LEN),
          this.mats.concrete,
        );
        cap.position.set(wx, 2.42, 0);
        seg.add(cap);
      });

      // Instanced wooden sleepers for all 3 lanes
      const sleepersPerLane = 20;
      const sleeperInst = new THREE.InstancedMesh(sleeperGeo, this.mats.wood, sleepersPerLane * 3);
      sleeperInst.receiveShadow = true;
      let idx = 0;
      for (const laneX of LANE_POSITIONS) {
        for (let i = 0; i < sleepersPerLane; i++) {
          const lz = -SCENERY_SEG_LEN * 0.5 + (i + 0.5) * (SCENERY_SEG_LEN / sleepersPerLane);
          _pos.set(laneX, 0.03, lz);
          _quat.identity();
          _scale.set(1, 1, 1);
          _mat4.compose(_pos, _quat, _scale);
          sleeperInst.setMatrixAt(idx++, _mat4);
        }
      }
      sleeperInst.instanceMatrix.needsUpdate = true;
      sleeperInst.computeBoundingSphere();
      seg.add(sleeperInst);

      // Gleaming steel rails + overhead catenary wire
      for (const laneX of LANE_POSITIONS) {
        [-0.74, 0.74].forEach((rx) => {
          const rail = new THREE.Mesh(railGeo, this.mats.steel);
          rail.position.set(laneX + rx, 0.11, 0);
          seg.add(rail);
        });
        const wire = new THREE.Mesh(wireGeo, this.mats.darkSteel);
        wire.position.set(laneX, 6.62, 0);
        seg.add(wire);
      }

      // Overhead catenary gantry spanning trackbed
      const gantry = buildCatenaryGantry(this.mats);
      gantry.position.set(0, 0, -4);
      seg.add(gantry);

      // Flanking detailed architectural buildings & skyscrapers with photorealistic facade textures
      const rng = createSeededRng(700 + s * 97);
      const castTreeShadow = !this.isSoftwareGl;
      for (const side of [-1, 1]) {
        for (let b = 0; b < 2; b++) {
          const bw = 9.0 + rng() * 3.8;
          const bd = 13.0 + rng() * 2.4;
          const bh = 11.5 + rng() * 11.5;
          const variant = (s + b + (side > 0 ? 1 : 0)) % 3;
          const bldg = buildDetailedBuilding(this.mats, variant, bw, bh, bd, false);
          bldg.position.set(
            side * (10.6 + bw * 0.5 + rng() * 1.4),
            -0.08,
            -8 + b * 16 + (rng() - 0.5) * 1.2,
          );
          seg.add(bldg);
        }

        // Tall photorealistic concrete+glass residential skyscraper row behind foreground avenue
        const sw = 11.5 + rng() * 4.5;
        const sd = 13.5 + rng() * 4.0;
        const sh = 24.0 + rng() * 16.0;
        const sky = buildDetailedBuilding(this.mats, 2, sw, sh, sd, true);
        sky.position.set(
          side * (23.5 + sw * 0.5 + rng() * 4.5),
          -0.1,
          (rng() - 0.5) * 12,
        );
        seg.add(sky);

        // Varied organic street trees (oak, tiered chestnut, twin linden, curved elm, young maple) with existing bark & foliage textures
        const treeVariant = s * 3 + (side > 0 ? 2 : 0);
        const archetype = treeVariant % 5;
        const tree = buildStylizedTree(this.mats, treeVariant, castTreeShadow);
        const treeScale = 0.84 + rng() * 0.32;
        const heightStretch = 0.9 + rng() * 0.24;
        tree.scale.set(treeScale, treeScale * heightStretch, treeScale);
        tree.rotation.y = rng() * Math.PI * 2;
        const outwardPad = archetype === 0 ? 0.32 : archetype === 1 ? 0.16 : 0.08;
        tree.position.set(side * (7.6 + outwardPad), 0, -6 + rng() * 12);
        seg.add(tree);

        // Trackside lamp posts (CC0 double-arm GLB + glowing warm lantern lenses)
        if (this.models.lampDouble) {
          const lamp = this.models.lampDouble.clone(true);
          lamp.position.set(side * 6.5, 0.15, -11);
          [-0.62, 0.62].forEach((hx) => {
            const bulb = new THREE.Mesh(
              new THREE.BoxGeometry(0.28, 0.1, 0.22),
              this.mats.headlight,
            );
            bulb.position.set(hx, 5.42, 0);
            lamp.add(bulb);
          });
          seg.add(lamp);
        } else {
          const pole = new THREE.Mesh(
            new THREE.CylinderGeometry(0.08, 0.1, 5.2, 6),
            this.mats.darkSteel,
          );
          pole.position.set(side * 6.5, 2.6, -11);
          seg.add(pole);
          const lampHead = new THREE.Mesh(
            new THREE.BoxGeometry(0.7, 0.16, 0.32),
            this.mats.headlight,
          );
          lampHead.position.set(side * 6.2, 5.2, -11);
          seg.add(lampHead);
        }
      }

      this.sceneryGroups.push(seg);
      this.scene.add(seg);
    }
  }

  private clearDynamicEntities(): void {
    for (const m of this.obstacleMeshes.values()) this.worldRoot.remove(m);
    for (const m of this.coinMeshes.values()) this.worldRoot.remove(m);
    for (const m of this.powerupMeshes.values()) this.worldRoot.remove(m);
    this.obstacleMeshes.clear();
    this.coinMeshes.clear();
    this.powerupMeshes.clear();
    this.obstacles = [];
    this.coins = [];
    this.powerups = [];
  }

  private resetWorldEntities(): void {
    this.clearDynamicEntities();
    this.rng = createSeededRng((Date.now() ^ 0x5f3759df) >>> 0);
    this.nextChunkIndex = 0;
    this.farthestChunkZ = -6;
    for (let i = 0; i < 6; i++) {
      this.spawnNextChunk();
    }
    this.syncEntityMeshes();
    this.updateActorVisuals(0.016);
  }

  private spawnNextChunk(): void {
    const difficulty = Math.min(1, this.state.elapsed / 75);
    const chunk = generatePatternChunk(
      this.nextChunkIndex,
      this.farthestChunkZ,
      this.rng,
      this.state.nextEntityId,
      difficulty,
    );
    this.state.nextEntityId = chunk.nextId;
    this.nextChunkIndex += 1;
    this.farthestChunkZ -= CHUNK_LENGTH;

    for (const obs of chunk.obstacles) {
      this.obstacles.push(obs);
      const mesh = this.createObstacleMesh(obs);
      mesh.position.set(LANE_POSITIONS[obs.lane], 0, obs.z);
      this.obstacleMeshes.set(obs.id, mesh);
      this.worldRoot.add(mesh);
    }

    for (const c of chunk.coins) {
      this.coins.push(c);
      const mesh = buildCoinMesh(this.mats);
      mesh.position.set(c.x, c.y, c.z);
      this.coinMeshes.set(c.id, mesh);
      this.worldRoot.add(mesh);
    }

    for (const pu of chunk.powerups) {
      this.powerups.push(pu);
      const mesh = buildPowerUpMesh(pu.type, this.mats);
      mesh.position.set(LANE_POSITIONS[pu.lane], pu.y, pu.z);
      this.powerupMeshes.set(pu.id, mesh);
      this.worldRoot.add(mesh);
    }
  }

  private updateClouds(dt: number): void {
    for (const c of this.clouds) {
      c.group.position.x += c.speed * dt;
      c.group.position.y = c.baseY + Math.sin(this.animPhase * 0.35 + c.phase) * 0.55;
      if (c.group.position.x > 58) c.group.position.x = -58;
    }
  }

  private handleEvents(events: SimEvent[]): void {
    for (let i = 0; i < events.length; i++) {
      const e = events[i];
      switch (e.type) {
        case 'coin':
          this.audio.playCoin(e.combo ?? 1);
          this.vfx.emitCoinPickup(this.state.player.x, this.state.player.y + 1.0, 0, e.combo ?? 1);
          break;
        case 'jump':
          this.audio.playJump();
          this.vfx.emitJump(this.state.player.x, this.state.player.y, 0.08, this.state.powerups.sneakers > 0);
          break;
        case 'land':
          this.audio.playLand(e.intensity ?? 0.5);
          this.vfx.emitLand(this.state.player.x, this.state.player.y, 0, e.intensity ?? 0.5);
          break;
        case 'roll':
          this.audio.playRoll();
          this.vfx.emitSlideWake(
            this.state.player.x,
            this.state.player.y,
            0.1,
            this.state.speed,
            this.state.player.groundY > 0.5,
          );
          break;
        case 'lane': {
          this.audio.playLane();
          const dir = this.state.player.lane - this.state.player.prevLane;
          this.vfx.emitLaneSwitch(this.state.player.x, this.state.player.y, 0.14, dir === 0 ? 1 : dir);
          break;
        }
        case 'powerup':
          this.audio.playPowerUp();
          this.vfx.emitPowerUp(this.state.player.x, this.state.player.y + 1.1, 0, e.powerup);
          break;
        case 'hoverboard_on':
          this.audio.playHoverboardOn();
          this.vfx.emitHoverboardOn(this.state.player.x, this.state.player.y, 0);
          break;
        case 'hoverboard_break':
          this.audio.playHoverboardBreak();
          this.cameraShakeTrauma = Math.min(1, this.cameraShakeTrauma + 0.72);
          this.vfx.emitHoverboardBreak(this.state.player.x, this.state.player.y + 0.85, -0.4);
          break;
        case 'stumble':
          this.audio.playStumble();
          this.cameraShakeTrauma = Math.min(1, this.cameraShakeTrauma + 0.52);
          this.vfx.emitStumble(this.state.player.x, this.state.player.y + 1.0, -0.1);
          break;
        case 'crash':
          this.audio.playCrash();
          this.cameraShakeTrauma = 1.0;
          this.vfx.emitCrash(this.state.player.x, this.state.player.y + 1.05, -0.25);
          break;
        case 'train_horn':
          this.audio.playTrainHorn();
          break;
      }
    }
  }

  private syncEntityMeshes(): void {
    for (let i = this.obstacles.length - 1; i >= 0; i--) {
      const obs = this.obstacles[i];
      const mesh = this.obstacleMeshes.get(obs.id);
      if (obs.destroyed || obs.z > 28) {
        if (mesh) {
          this.worldRoot.remove(mesh);
          this.obstacleMeshes.delete(obs.id);
        }
        this.obstacles.splice(i, 1);
      } else if (mesh) {
        mesh.position.z = obs.z;
      }
    }

    const spin = this.animPhase * 3.6;
    for (let i = this.coins.length - 1; i >= 0; i--) {
      const c = this.coins[i];
      const mesh = this.coinMeshes.get(c.id);
      if (c.collected || c.z > 16) {
        if (mesh) {
          this.worldRoot.remove(mesh);
          this.coinMeshes.delete(c.id);
        }
        this.coins.splice(i, 1);
      } else if (mesh) {
        mesh.position.set(c.x, c.y + Math.sin(this.animPhase * 3 + c.id) * 0.1, c.z);
        mesh.rotation.y = spin + c.id * 0.35;
      }
    }

    for (let i = this.powerups.length - 1; i >= 0; i--) {
      const pu = this.powerups[i];
      const mesh = this.powerupMeshes.get(pu.id);
      if (pu.collected || pu.z > 16) {
        if (mesh) {
          this.worldRoot.remove(mesh);
          this.powerupMeshes.delete(pu.id);
        }
        this.powerups.splice(i, 1);
      } else if (mesh) {
        mesh.position.set(
          LANE_POSITIONS[pu.lane],
          pu.y + Math.sin(this.animPhase * 3.2 + pu.id) * 0.18,
          pu.z,
        );
        mesh.rotation.y = this.animPhase * 2.1;
      }
    }
  }

  private updateActorVisuals(dt: number): void {
    const p = this.state.player;
    const isRolling = p.rollTimer > 0 && p.onGround;
    const isFlying = this.state.powerups.jetpack > 0;
    const onBoard = this.state.powerups.hoverboard > 0;
    const isDead = this.state.deathReason !== null;

    this.runner.root.position.set(p.x, p.y, 0);
    this.runner.shadowDisc.position.y = Math.max(0.025, p.groundY - p.y + 0.025);
    const heightAboveGround = Math.max(0, p.y - p.groundY);
    this.runner.shadowDisc.scale.setScalar(Math.max(0.35, 1 - heightAboveGround * 0.11));

    this.runner.bodyPivot.visible =
      p.invulnTimer <= 0 || isFlying || Math.floor(this.animPhase * 16) % 2 === 0;

    this.runner.jetpackAttach.visible = isFlying;
    if (isFlying) {
      const f = 0.8 + Math.sin(this.animPhase * 42) * 0.25;
      this.runner.jetFlameLeft.scale.set(1, f, 1);
      this.runner.jetFlameRight.scale.set(1, f, 1);
    }
    this.runner.hoverboardAttach.visible = onBoard;
    this.runner.magnetAura.visible = this.state.powerups.magnet > 0;
    if (this.runner.magnetAura.visible) {
      this.runner.magnetAura.rotation.z = this.animPhase * 2.5;
      this.runner.magnetAura.scale.setScalar(0.92 + Math.sin(this.animPhase * 8) * 0.1);
    }
    const sneakersOn = this.state.powerups.sneakers > 0;
    this.runner.sneakerGlowLeft.visible = sneakersOn;
    this.runner.sneakerGlowRight.visible = sneakersOn;

    // Continuous cinematic trails: hoverboard sparks, jetpack plasma/smoke & slide wake
    if (this.state.phase === 'playing' && !isDead) {
      if (onBoard && p.onGround) {
        this.hoverTrailTimer -= dt;
        if (this.hoverTrailTimer <= 0) {
          this.hoverTrailTimer = 0.032;
          this.vfx.emitHoverboardTrail(p.x, p.y, 0, this.state.speed);
        }
      }
      if (isFlying) {
        this.jetTrailTimer -= dt;
        if (this.jetTrailTimer <= 0) {
          this.jetTrailTimer = 0.042;
          this.vfx.emitJetpackExhaust(p.x, p.y, 0);
        }
      }
      if (isRolling && !onBoard) {
        this.slideWakeTimer -= dt;
        if (this.slideWakeTimer <= 0) {
          this.slideWakeTimer = 0.055;
          this.vfx.emitSlideWake(p.x, p.y, 0.14, this.state.speed, p.groundY > 0.5);
        }
      }
    }

    const bp = this.runner.bodyPivot;
    const { leftArm, rightArm, leftLeg, rightLeg, head } = this.runner;

    // Reset secondary axes gently so transitions between states stay clean
    const resetExtras = () => {
      leftArm.hip.rotation.y = 0;
      rightArm.hip.rotation.y = 0;
      leftLeg.hip.rotation.y = 0;
      rightLeg.hip.rotation.y = 0;
      leftLeg.hip.rotation.z = 0;
      rightLeg.hip.rotation.z = 0;
      head.rotation.set(0, 0, 0);
    };

    const stride = p.runCycleDist * 1.15;
    const lPhase = Math.sin(stride);
    const rPhase = -lPhase;
    const lSwing = Math.max(0, Math.cos(stride + 0.45));
    const rSwing = Math.max(0, Math.cos(stride + Math.PI + 0.45));
    const lArmDrive = -lPhase;
    const rArmDrive = -rPhase;
    const wobble = p.stumbleTimer > 0 ? Math.sin(this.animPhase * 28) * 0.22 : 0;

    // Shared running pose targets so crouch recovery blends seamlessly back into live stride
    const speedFactor = THREE.MathUtils.clamp((this.state.speed - 14) / 20, 0, 1);
    const runBpRotX = -0.18 - speedFactor * 0.08;
    const runBpRotY = lPhase * 0.21;
    const runBpRotZ = -p.laneTilt * 0.72 + wobble - lPhase * 0.05;
    const runBpPosY = Math.abs(Math.sin(stride)) * 0.125;
    const runLLegHipX = lPhase * 0.84 + 0.12;
    const runRLegHipX = rPhase * 0.84 + 0.12;
    const runLLegKneeX = -(0.16 + lSwing * 1.24 + Math.max(0, -lPhase) * 0.24);
    const runRLegKneeX = -(0.16 + rSwing * 1.24 + Math.max(0, -rPhase) * 0.24);
    const runLArmHipX = lArmDrive * 0.82 + 0.1;
    const runLArmHipZ = -0.22 - Math.max(0, -lArmDrive) * 0.06;
    const runLArmHipY = Math.max(0, lArmDrive) * -0.16;
    const runLArmElbowX = 1.42 + Math.max(0, lArmDrive) * 0.3;
    const runRArmHipX = rArmDrive * 0.82 + 0.1;
    const runRArmHipZ = 0.22 + Math.max(0, -rArmDrive) * 0.06;
    const runRArmHipY = Math.max(0, rArmDrive) * 0.16;
    const runRArmElbowX = 1.42 + Math.max(0, rArmDrive) * 0.3;
    const runHeadRotY = -runBpRotY * 0.72;
    const runHeadRotX = 0.14 + Math.abs(Math.sin(stride)) * 0.03;

    if (isDead) {
      bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, -1.25, 9, dt);
      bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, 0, 10, dt);
      bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, 0.45, 7, dt);
      bp.position.y = THREE.MathUtils.damp(bp.position.y, -0.25, 8, dt);
      bp.position.z = THREE.MathUtils.damp(bp.position.z, 0, 10, dt);
      bp.scale.set(1, 1, 1);
      this.runner.shadowDisc.position.z = THREE.MathUtils.damp(this.runner.shadowDisc.position.z, 0, 12, dt);
      resetExtras();
      leftArm.hip.rotation.z = -0.42;
      rightArm.hip.rotation.z = 0.48;
      leftArm.joint.rotation.x = 0.65;
      rightArm.joint.rotation.x = 0.45;
      leftLeg.joint.rotation.x = -0.68;
      rightLeg.joint.rotation.x = -0.48;
    } else if (isRolling) {
      // Natural athletic low crouch / parkour duck-glide (zero cartoony squash distortion!)
      // Normalized progress u: 0 (pressed down) -> 1 (back standing in stride)
      const u = THREE.MathUtils.clamp(1 - p.rollTimer / ROLL_DURATION, 0, 1);
      let env = 1;
      if (u < 0.16) {
        const t = u / 0.16;
        env = 1 - Math.pow(1 - t, 3); // crisp athletic drop-in
      } else if (u > 0.76) {
        const t = (u - 0.76) / 0.24;
        env = 1 - (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2); // springy rise to sprint
      }
      // Subtle alive weight shift & breathing bounce during the hold so pose never looks frozen
      const holdPhase = THREE.MathUtils.clamp((u - 0.16) / 0.6, 0, 1);
      const settle = Math.sin(holdPhase * Math.PI);
      const sway = Math.sin(holdPhase * Math.PI * 2) * env;
      const mix = (a: number, b: number) => THREE.MathUtils.lerp(a, b, env);

      // Sleek narrow-stance athletic sprinter duck-glide:
      // - Torso pitched low (~65 deg) so head/cap stay below ~1.13m under high barriers (1.18m/1.26m)
      // - Hips stay naturally ABOVE knees (no wide symmetric "frog" squat!)
      // - Legs stay hip-width apart with subtle fore-aft athletic stagger & grounded soles
      const crouchBpRotX = -1.16 - settle * 0.025;
      const crouchBpRotY = (onBoard ? 0.26 : 0.04) + sway * 0.03;
      const crouchBpRotZ = -p.laneTilt * 0.55 + sway * 0.02;
      const crouchBpPosY = 0.228 - settle * 0.008;
      const crouchBpPosZ = 0.52;

      const crouchLLegHipX = 2.52 + settle * 0.02 + sway * 0.05;
      const crouchRLegHipX = 2.46 + settle * 0.02 - sway * 0.05;
      const crouchLLegKneeX = -1.36 - settle * 0.02;
      const crouchRLegKneeX = -1.44 - settle * 0.02;
      const crouchLLegHipZ = -0.06;
      const crouchRLegHipZ = 0.06;
      const crouchLLegHipY = -0.02;
      const crouchRLegHipY = 0.02;

      // Asymmetric sprinter counter-balance arms (clear outside knees, natural forward/back drive)
      const armSpread = onBoard ? 0.58 : 0.24;
      const crouchLArmHipX = 1.44 + sway * 0.12;
      const crouchRArmHipX = 0.54 - sway * 0.12;
      const crouchLArmHipZ = -armSpread;
      const crouchRArmHipZ = armSpread;
      const crouchLArmElbowX = 1.24 + settle * 0.05;
      const crouchRArmElbowX = 1.32 + settle * 0.05;

      // Counter-pitch head up so eyes remain locked straight ahead down the tracks
      const crouchHeadRotX = 1.06 + settle * 0.025;
      const crouchHeadRotY = -crouchBpRotY * 0.6;

      const rate = u < 0.2 ? 22 : 16;
      bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, mix(runBpRotX, crouchBpRotX), rate, dt);
      bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, mix(runBpRotY, crouchBpRotY), rate, dt);
      bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, mix(runBpRotZ, crouchBpRotZ), rate, dt);
      bp.position.y = THREE.MathUtils.damp(bp.position.y, mix(runBpPosY, crouchBpPosY), rate, dt);
      bp.position.z = THREE.MathUtils.damp(bp.position.z, mix(0, crouchBpPosZ), rate, dt);
      bp.scale.set(
        THREE.MathUtils.damp(bp.scale.x, 1, 18, dt),
        THREE.MathUtils.damp(bp.scale.y, 1, 18, dt),
        THREE.MathUtils.damp(bp.scale.z, 1, 18, dt),
      );
      this.runner.shadowDisc.position.z = THREE.MathUtils.damp(
        this.runner.shadowDisc.position.z,
        mix(0, -0.4),
        14,
        dt,
      );

      leftLeg.hip.rotation.x = THREE.MathUtils.damp(leftLeg.hip.rotation.x, mix(runLLegHipX, crouchLLegHipX), rate, dt);
      rightLeg.hip.rotation.x = THREE.MathUtils.damp(rightLeg.hip.rotation.x, mix(runRLegHipX, crouchRLegHipX), rate, dt);
      leftLeg.joint.rotation.x = THREE.MathUtils.damp(leftLeg.joint.rotation.x, mix(runLLegKneeX, crouchLLegKneeX), rate, dt);
      rightLeg.joint.rotation.x = THREE.MathUtils.damp(rightLeg.joint.rotation.x, mix(runRLegKneeX, crouchRLegKneeX), rate, dt);
      leftLeg.hip.rotation.y = THREE.MathUtils.damp(leftLeg.hip.rotation.y, mix(0, crouchLLegHipY), rate, dt);
      rightLeg.hip.rotation.y = THREE.MathUtils.damp(rightLeg.hip.rotation.y, mix(0, crouchRLegHipY), rate, dt);
      leftLeg.hip.rotation.z = THREE.MathUtils.damp(leftLeg.hip.rotation.z, mix(0, crouchLLegHipZ), rate, dt);
      rightLeg.hip.rotation.z = THREE.MathUtils.damp(rightLeg.hip.rotation.z, mix(0, crouchRLegHipZ), rate, dt);

      leftArm.hip.rotation.x = THREE.MathUtils.damp(leftArm.hip.rotation.x, mix(runLArmHipX, crouchLArmHipX), rate, dt);
      rightArm.hip.rotation.x = THREE.MathUtils.damp(rightArm.hip.rotation.x, mix(runRArmHipX, crouchRArmHipX), rate, dt);
      leftArm.hip.rotation.y = THREE.MathUtils.damp(leftArm.hip.rotation.y, mix(runLArmHipY, 0), rate, dt);
      rightArm.hip.rotation.y = THREE.MathUtils.damp(rightArm.hip.rotation.y, mix(runRArmHipY, 0), rate, dt);
      leftArm.hip.rotation.z = THREE.MathUtils.damp(leftArm.hip.rotation.z, mix(runLArmHipZ, crouchLArmHipZ), rate, dt);
      rightArm.hip.rotation.z = THREE.MathUtils.damp(rightArm.hip.rotation.z, mix(runRArmHipZ, crouchRArmHipZ), rate, dt);
      leftArm.joint.rotation.x = THREE.MathUtils.damp(leftArm.joint.rotation.x, mix(runLArmElbowX, crouchLArmElbowX), rate, dt);
      rightArm.joint.rotation.x = THREE.MathUtils.damp(rightArm.joint.rotation.x, mix(runRArmElbowX, crouchRArmElbowX), rate, dt);

      head.rotation.x = THREE.MathUtils.damp(head.rotation.x, mix(runHeadRotX, crouchHeadRotX), rate, dt);
      head.rotation.y = THREE.MathUtils.damp(head.rotation.y, mix(runHeadRotY, crouchHeadRotY), rate, dt);
      head.rotation.z = THREE.MathUtils.damp(head.rotation.z, 0, rate, dt);
    } else if (isFlying) {
      bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, -0.32, 10, dt);
      bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, 0, 10, dt);
      bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, -p.laneTilt * 0.9, 10, dt);
      bp.position.y = Math.sin(this.animPhase * 6) * 0.1;
      bp.position.z = THREE.MathUtils.damp(bp.position.z, 0, 12, dt);
      bp.scale.set(1, 1, 1);
      this.runner.shadowDisc.position.z = THREE.MathUtils.damp(this.runner.shadowDisc.position.z, 0, 12, dt);
      resetExtras();
      leftLeg.hip.rotation.x = -0.28;
      rightLeg.hip.rotation.x = -0.14;
      leftLeg.joint.rotation.x = -0.62;
      rightLeg.joint.rotation.x = -0.36;
      leftArm.hip.rotation.x = 0.36;
      rightArm.hip.rotation.x = 0.36;
      leftArm.hip.rotation.z = -0.44;
      rightArm.hip.rotation.z = 0.44;
      leftArm.joint.rotation.x = 0.88;
      rightArm.joint.rotation.x = 0.88;
      head.rotation.x = 0.22;
    } else if (onBoard && p.onGround) {
      bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, -0.1, 12, dt);
      bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, 0.42, 10, dt);
      bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, -p.laneTilt * 0.95, 12, dt);
      bp.position.y = 0.2 + Math.sin(this.animPhase * 7) * 0.05;
      bp.position.z = THREE.MathUtils.damp(bp.position.z, 0, 12, dt);
      bp.scale.set(p.squashX, p.squashY, p.squashX);
      this.runner.shadowDisc.position.z = THREE.MathUtils.damp(this.runner.shadowDisc.position.z, 0, 12, dt);
      resetExtras();
      leftLeg.hip.rotation.x = 0.3;
      rightLeg.hip.rotation.x = -0.24;
      leftLeg.joint.rotation.x = -0.46;
      rightLeg.joint.rotation.x = -0.34;
      leftArm.hip.rotation.x = 0.12;
      rightArm.hip.rotation.x = -0.1;
      leftArm.hip.rotation.z = -0.76;
      rightArm.hip.rotation.z = 0.76;
      leftArm.joint.rotation.x = 0.46;
      rightArm.joint.rotation.x = 0.46;
      head.rotation.y = -0.32;
    } else {
      bp.position.z = THREE.MathUtils.damp(bp.position.z, 0, 14, dt);
      this.runner.shadowDisc.position.z = THREE.MathUtils.damp(this.runner.shadowDisc.position.z, 0, 14, dt);
      leftLeg.hip.rotation.y = THREE.MathUtils.damp(leftLeg.hip.rotation.y, 0, 16, dt);
      rightLeg.hip.rotation.y = THREE.MathUtils.damp(rightLeg.hip.rotation.y, 0, 16, dt);
      leftLeg.hip.rotation.z = THREE.MathUtils.damp(leftLeg.hip.rotation.z, 0, 16, dt);
      rightLeg.hip.rotation.z = THREE.MathUtils.damp(rightLeg.hip.rotation.z, 0, 16, dt);

      if (!p.onGround) {
        // Dynamic mid-air athletic stride: knees tucked naturally backward, elbows bent forward & clear of ribs
        bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, -0.18, 12, dt);
        bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, 0.14, 10, dt);
        bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, -p.laneTilt * 0.85, 12, dt);
        bp.position.y = THREE.MathUtils.damp(bp.position.y, 0, 12, dt);

        leftLeg.hip.rotation.x = 0.96;
        leftLeg.joint.rotation.x = -1.18;
        rightLeg.hip.rotation.x = -0.52;
        rightLeg.joint.rotation.x = -0.78;

        leftArm.hip.rotation.x = -0.52;
        leftArm.hip.rotation.z = -0.28;
        leftArm.hip.rotation.y = 0.06;
        leftArm.joint.rotation.x = 1.42;

        rightArm.hip.rotation.x = 0.88;
        rightArm.hip.rotation.z = 0.26;
        rightArm.hip.rotation.y = 0.14;
        rightArm.joint.rotation.x = 1.56;

        head.rotation.x = 0.12;
        head.rotation.y = -0.1;
      } else {
        // Natural athletic running gait:
        // - Broad, relaxed shoulders with arms swinging clear outside torso (left -Z, right +Z)
        // - Forearms bent FORWARD (+X elbow) toward chest, slight inward cross on drive
        // - Knees bending BACKWARD (-X knee) with crisp heel kick on recovery swing
        // - Counter-rotating torso & stabilized head looking straight down the tracks
        bp.rotation.x = THREE.MathUtils.damp(bp.rotation.x, runBpRotX, 10, dt);
        bp.rotation.y = THREE.MathUtils.damp(bp.rotation.y, runBpRotY, 16, dt);
        bp.rotation.z = THREE.MathUtils.damp(bp.rotation.z, runBpRotZ, 12, dt);
        bp.position.y = THREE.MathUtils.damp(bp.position.y, runBpPosY, 16, dt);

        leftLeg.hip.rotation.x = THREE.MathUtils.damp(leftLeg.hip.rotation.x, runLLegHipX, 20, dt);
        rightLeg.hip.rotation.x = THREE.MathUtils.damp(rightLeg.hip.rotation.x, runRLegHipX, 20, dt);
        leftLeg.joint.rotation.x = THREE.MathUtils.damp(leftLeg.joint.rotation.x, runLLegKneeX, 20, dt);
        rightLeg.joint.rotation.x = THREE.MathUtils.damp(rightLeg.joint.rotation.x, runRLegKneeX, 20, dt);

        leftArm.hip.rotation.x = THREE.MathUtils.damp(leftArm.hip.rotation.x, runLArmHipX, 20, dt);
        leftArm.hip.rotation.z = THREE.MathUtils.damp(leftArm.hip.rotation.z, runLArmHipZ, 20, dt);
        leftArm.hip.rotation.y = THREE.MathUtils.damp(leftArm.hip.rotation.y, runLArmHipY, 20, dt);
        leftArm.joint.rotation.x = THREE.MathUtils.damp(leftArm.joint.rotation.x, runLArmElbowX, 20, dt);

        rightArm.hip.rotation.x = THREE.MathUtils.damp(rightArm.hip.rotation.x, runRArmHipX, 20, dt);
        rightArm.hip.rotation.z = THREE.MathUtils.damp(rightArm.hip.rotation.z, runRArmHipZ, 20, dt);
        rightArm.hip.rotation.y = THREE.MathUtils.damp(rightArm.hip.rotation.y, runRArmHipY, 20, dt);
        rightArm.joint.rotation.x = THREE.MathUtils.damp(rightArm.joint.rotation.x, runRArmElbowX, 20, dt);

        // Stabilized head counters torso twist so gaze stays locked ahead
        head.rotation.y = THREE.MathUtils.damp(head.rotation.y, runHeadRotY, 18, dt);
        head.rotation.x = THREE.MathUtils.damp(head.rotation.x, runHeadRotX, 18, dt);
      }
      // Subtle secondary motion on backpack & draped hood lagging slightly behind stride and jumps
      if (this.runner.backpackAttach) {
        const lagBounce = Math.sin(stride * 2 - 0.85) * (p.onGround ? 0.018 : 0.008);
        const jumpLag = p.onGround ? 0 : THREE.MathUtils.clamp(-p.vy * 0.006, -0.05, 0.06);
        this.runner.backpackAttach.position.y = THREE.MathUtils.damp(
          this.runner.backpackAttach.position.y,
          1.24 + lagBounce + jumpLag,
          18,
          dt,
        );
        this.runner.backpackAttach.rotation.z = THREE.MathUtils.damp(
          this.runner.backpackAttach.rotation.z,
          -p.laneTilt * 0.35 + lPhase * 0.045,
          16,
          dt,
        );
        this.runner.backpackAttach.rotation.x = THREE.MathUtils.damp(
          this.runner.backpackAttach.rotation.x,
          (p.onGround ? -Math.abs(Math.sin(stride - 0.6)) * 0.06 : -0.08) + jumpLag * 0.9,
          16,
          dt,
        );
      }
      if (this.runner.hoodAttach) {
        const hoodLag = p.onGround ? Math.sin(stride * 2 - 1.1) * 0.012 : THREE.MathUtils.clamp(-p.vy * 0.004, -0.03, 0.035);
        this.runner.hoodAttach.position.y = THREE.MathUtils.damp(
          this.runner.hoodAttach.position.y,
          1.485 + hoodLag,
          20,
          dt,
        );
        this.runner.hoodAttach.rotation.x = THREE.MathUtils.damp(
          this.runner.hoodAttach.rotation.x,
          (p.onGround ? -0.04 : -0.14) - speedFactor * 0.08,
          16,
          dt,
        );
      }
      bp.scale.set(p.squashX, p.squashY, p.squashX);
    }

    // Footstep ballast sprays & billowing dust puffs synced to hero stride half-cycles
    if (!isDead && !isFlying && !isRolling && !onBoard && p.onGround) {
      const stepHalf = Math.floor(stride / Math.PI);
      if (stepHalf !== this.lastHeroStepHalf) {
        this.lastHeroStepHalf = stepHalf;
        const footSide = stepHalf % 2 === 0 ? -0.18 : 0.18;
        this.vfx.emitFootstep(p.x + footSide, p.y, 0.16, this.state.speed, p.groundY > 0.5);
      }
    }

    // Chasing Inspector with anatomically correct articulated running cycle
    const showInspector = this.state.phase === 'title' || p.inspectorZ < 14;
    this.inspector.root.visible = showInspector;
    if (showInspector) {
      const targetInspX = this.state.phase === 'title' ? -1.35 : p.x * 0.94;
      const inspZ = this.state.phase === 'title' ? 3.2 : isDead ? 1.15 : p.inspectorZ;
      this.inspector.root.position.x = THREE.MathUtils.damp(
        this.inspector.root.position.x,
        targetInspX,
        6.5,
        dt,
      );
      this.inspector.root.position.z = inspZ;
      this.inspector.root.position.y = 0;

      const iStride = p.runCycleDist * 1.1 + 1.2;
      const iL = Math.sin(iStride);
      const iR = -iL;
      const iSwingL = Math.max(0, Math.cos(iStride + 0.45));
      const iSwingR = Math.max(0, Math.cos(iStride + Math.PI + 0.45));
      const iLatVel = THREE.MathUtils.clamp((targetInspX - this.inspector.root.position.x) * 0.14, -0.22, 0.22);

      const iSpeedFactor = THREE.MathUtils.clamp((this.state.speed - 14) / 22, 0, 1);
      this.inspector.bodyPivot.position.y = Math.abs(Math.sin(iStride)) * 0.115;
      this.inspector.bodyPivot.rotation.x = -0.17 - iSpeedFactor * 0.045;
      this.inspector.bodyPivot.rotation.y = iL * 0.18;
      this.inspector.bodyPivot.rotation.z = -iLatVel - iL * 0.04;

      this.inspector.head.rotation.x = 0.14 + Math.abs(Math.sin(iStride)) * 0.025 + iSpeedFactor * 0.03;
      this.inspector.head.rotation.y = -this.inspector.bodyPivot.rotation.y * 0.7;

      this.inspector.leftLeg.hip.rotation.x = iL * 0.8 + 0.1;
      this.inspector.leftLeg.joint.rotation.x = -(0.16 + iSwingL * 1.18 + Math.max(0, -iL) * 0.22);
      this.inspector.rightLeg.hip.rotation.x = iR * 0.8 + 0.1;
      this.inspector.rightLeg.joint.rotation.x = -(0.16 + iSwingR * 1.18 + Math.max(0, -iR) * 0.22);

      this.inspector.leftArm.hip.rotation.x = -iL * 0.78 + 0.1;
      this.inspector.leftArm.hip.rotation.z = -0.22 - Math.max(0, iL) * 0.05;
      this.inspector.leftArm.joint.rotation.x = 1.38 + Math.max(0, -iL) * 0.24;
      this.inspector.rightArm.hip.rotation.x = isDead ? 1.45 : -iR * 0.68 + 0.2;
      this.inspector.rightArm.hip.rotation.z = 0.22 + Math.max(0, iR) * 0.05;
      this.inspector.rightArm.joint.rotation.x = isDead ? 0.35 : 1.18 + Math.max(0, -iR) * 0.2;

      // Secondary bounce & whip motion on duty belt gear and radio antenna (mirroring hero backpack/hood lag)
      if (this.inspector.beltGearAttach) {
        this.inspector.beltGearAttach.position.y = THREE.MathUtils.damp(
          this.inspector.beltGearAttach.position.y,
          Math.sin(iStride * 2 - 0.8) * 0.008,
          20,
          dt,
        );
      }
      if (this.inspector.antennaAttach) {
        this.inspector.antennaAttach.rotation.x = THREE.MathUtils.damp(
          this.inspector.antennaAttach.rotation.x,
          0.16 + iSpeedFactor * 0.14 + Math.sin(iStride * 2 - 0.6) * 0.12,
          14,
          dt,
        );
        this.inspector.antennaAttach.rotation.z = THREE.MathUtils.damp(
          this.inspector.antennaAttach.rotation.z,
          0.08 - iLatVel * 1.1 + iL * 0.16,
          14,
          dt,
        );
      }

      // Inspector footstep dust & gravel kickup
      if (!isDead) {
        const inspStepHalf = Math.floor(iStride / Math.PI);
        if (inspStepHalf !== this.lastInspStepHalf) {
          this.lastInspStepHalf = inspStepHalf;
          const footSide = inspStepHalf % 2 === 0 ? -0.19 : 0.19;
          this.vfx.emitFootstep(
            this.inspector.root.position.x + footSide,
            0,
            this.inspector.root.position.z + 0.18,
            this.state.speed * 0.92,
            false,
          );
        }
      }
    }
  }

  private updateScenery(dz: number): void {
    const totalLen = SCENERY_SEGMENTS * SCENERY_SEG_LEN;
    for (let i = 0; i < this.sceneryGroups.length; i++) {
      const seg = this.sceneryGroups[i];
      seg.position.z += dz;
      if (seg.position.z > 38) {
        seg.position.z -= totalLen;
      }
    }
  }

  private updateCamera(dt: number): void {
    this.cameraTime += dt;
    this.cameraShakeTrauma = Math.max(0, this.cameraShakeTrauma - dt * 1.9);
    const shake = this.cameraShakeTrauma * this.cameraShakeTrauma;
    const sx = (Math.random() - 0.5) * 0.75 * shake;
    const sy = (Math.random() - 0.5) * 0.55 * shake;

    const p = this.state.player;
    if (this.state.phase === 'title') {
      const sway = Math.sin(this.cameraTime * 0.55) * 0.38;
      this.camera.position.x = THREE.MathUtils.damp(this.camera.position.x, -1.55 + sway, 3.0, dt);
      this.camera.position.y = THREE.MathUtils.damp(this.camera.position.y, 3.35 + Math.cos(this.cameraTime * 0.4) * 0.12, 3.0, dt);
      this.camera.position.z = THREE.MathUtils.damp(this.camera.position.z, 8.95, 3.0, dt);
      this.camera.fov = THREE.MathUtils.damp(this.camera.fov, 54, 4, dt);
      this.camera.updateProjectionMatrix();
      this.camera.lookAt(-0.1, 1.32, -10.5);
      return;
    }

    const jetBoost = this.state.powerups.jetpack > 0 ? 1 : 0;
    const speedRatio = Math.max(0, Math.min(1, (this.state.speed - BASE_SPEED) / 18));
    const targetFov = 58 + speedRatio * 9 + jetBoost * 6;
    this.camera.fov = THREE.MathUtils.damp(this.camera.fov, targetFov, 4.5, dt);
    this.camera.updateProjectionMatrix();

    const targetX = p.x * 0.68;
    const targetY = Math.max(3.85, p.y + 3.85) + jetBoost * 0.6;
    const targetZ = 7.45 + jetBoost * 1.4;

    this.camera.position.x = THREE.MathUtils.damp(this.camera.position.x, targetX, 7.5, dt) + sx;
    this.camera.position.y = THREE.MathUtils.damp(this.camera.position.y, targetY, 6.0, dt) + sy;
    this.camera.position.z = THREE.MathUtils.damp(this.camera.position.z, targetZ, 5.5, dt);

    const lookY = Math.max(1.45, p.y + 1.25);
    this.camera.lookAt(p.x * 0.48, lookY, -10.5);
  }

  private tick = (): void => {
    if (this.disposed) return;

    const now = performance.now();
    const rawDt = Math.max(0.001, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;
    const dt = Math.min(rawDt, 0.05);

    this.animPhase += dt;
    this.updateClouds(dt);

    if (this.state.phase === 'playing' || this.state.phase === 'title') {
      const prevPhase = this.state.phase;
      this.eventsBuffer.length = 0;

      stepSimulation(
        this.state,
        dt,
        this.obstacles,
        this.coins,
        this.powerups,
        this.eventsBuffer,
      );

      this.handleEvents(this.eventsBuffer);

      if (this.state.phase === 'playing' && this.state.deathReason === null && this.state.hitstopTimer <= 0) {
        const dz = this.state.speed * dt;
        this.farthestChunkZ += dz;
        this.updateScenery(dz);
        while (this.farthestChunkZ > -148) {
          this.spawnNextChunk();
        }
      }

      this.syncEntityMeshes();
      this.updateActorVisuals(dt);

      const nextPhase = this.state.phase as GamePhase;
      if (nextPhase !== prevPhase) {
        if (nextPhase === 'gameover') {
          saveBestScore(this.state.bestScore);
        }
        this.syncBodyState();
        this.pushHudSnapshot(true);
      }
    }

    // Keep cinematic VFX (smoke, blood droplets, sparks, shockwaves, decals, leaves) alive even during gameover!
    const vfxPlaying = this.state.phase === 'playing' && this.state.deathReason === null && this.state.hitstopTimer <= 0;
    const vfxDz = vfxPlaying ? this.state.speed * dt : 0;
    if (this.state.phase !== 'paused') {
      this.vfx.update(dt, vfxDz, vfxPlaying);
    }

    this.updateCamera(dt);
    this.renderer.render(this.scene, this.camera);

    if (now - this.lastHudPush >= 100) {
      this.pushHudSnapshot(false);
    }

    this.scheduleNextFrame();
  };

  private scheduleNextFrame(): void {
    if (this.disposed) return;
    if (this.isSoftwareGl) {
      this.isTimeoutFrame = true;
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
      gl.flush();
      const poll = () => {
        if (this.disposed) {
          if (sync && gl.deleteSync) gl.deleteSync(sync);
          return;
        }
        if (sync && gl.getSyncParameter && gl.getSyncParameter(sync, gl.SYNC_STATUS) === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 5);
        } else {
          if (sync && gl.deleteSync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(this.tick, 80);
        }
      };
      this.frameId = window.setTimeout(poll, 5);
    } else {
      this.isTimeoutFrame = false;
      this.frameId = window.requestAnimationFrame(this.tick);
    }
  }

  private syncBodyState(): void {
    document.body.dataset.state = this.state.phase;
  }

  private pushHudSnapshot(force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastHudPush < 95) return;
    this.lastHudPush = now;
    this.onHudUpdate({
      phase: this.state.phase,
      score: Math.round(this.state.score),
      bestScore: Math.round(this.state.bestScore),
      coins: this.state.coins,
      distance: Math.round(this.state.distance),
      multiplier: getActiveMultiplier(this.state),
      hoverboards: this.state.hoverboardsOwned,
      muted: this.audio.isMuted(),
      deathReason: this.state.deathReason,
      speedKmh: Math.round(this.state.speed * 2.6),
      powerups: { ...this.state.powerups },
      powerupMax: {
        magnet: MAGNET_DURATION,
        sneakers: SNEAKERS_DURATION,
        jetpack: JETPACK_DURATION,
        multiplier: MULTIPLIER_DURATION,
        hoverboard: HOVERBOARD_DURATION,
      },
    });
  }

  public startGame(): void {
    this.audio.unlock();
    const best = Math.max(this.state.bestScore, loadBestScore());
    this.state = createInitialRunState(best, 'playing');
    this.cameraShakeTrauma = 0;
    this.lastHeroStepHalf = -999;
    this.lastInspStepHalf = -999;
    this.vfx.clearTransients();
    this.resetWorldEntities();
    this.syncBodyState();
    this.pushHudSnapshot(true);
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
  }

  public togglePause(): void {
    if (this.state.phase === 'playing' && this.state.deathReason === null) {
      this.state.phase = 'paused';
      this.syncBodyState();
      this.pushHudSnapshot(true);
    } else if (this.state.phase === 'paused') {
      this.audio.unlock();
      this.state.phase = 'playing';
      this.lastFrameTime = performance.now();
      this.syncBodyState();
      this.pushHudSnapshot(true);
    }
  }

  public goToTitle(): void {
    const best = Math.max(this.state.bestScore, loadBestScore());
    this.state = createInitialRunState(best, 'title');
    this.cameraShakeTrauma = 0;
    this.lastHeroStepHalf = -999;
    this.lastInspStepHalf = -999;
    this.vfx.clearTransients();
    this.resetWorldEntities();
    this.syncBodyState();
    this.pushHudSnapshot(true);
  }

  public toggleMute(): void {
    this.audio.unlock();
    this.audio.toggleMute();
    this.pushHudSnapshot(true);
  }

  public moveLane(dir: -1 | 1): void {
    this.audio.unlock();
    const ev: SimEvent[] = [];
    if (requestLaneChange(this.state, dir, ev)) {
      this.handleEvents(ev);
    }
  }

  public triggerJump(): void {
    this.audio.unlock();
    requestJump(this.state);
  }

  public triggerRoll(): void {
    this.audio.unlock();
    const ev: SimEvent[] = [];
    requestRoll(this.state, ev);
    this.handleEvents(ev);
  }

  public triggerHoverboard(): void {
    this.audio.unlock();
    const ev: SimEvent[] = [];
    if (activateHoverboard(this.state, ev)) {
      this.handleEvents(ev);
      this.pushHudSnapshot(true);
    }
  }

  private handleKeyDown = (e: KeyboardEvent): void => {
    const code = e.code;
    if (
      code === 'ArrowUp' ||
      code === 'ArrowDown' ||
      code === 'ArrowLeft' ||
      code === 'ArrowRight' ||
      code === 'Space'
    ) {
      e.preventDefault();
    }

    if (e.repeat) return;

    if (code === 'KeyM') {
      this.toggleMute();
      return;
    }

    if (this.state.phase === 'title') {
      if (code === 'Enter' || code === 'Space') {
        this.startGame();
      }
      return;
    }

    if (this.state.phase === 'gameover') {
      if (code === 'Enter' || code === 'Space' || code === 'KeyR') {
        this.startGame();
      }
      return;
    }

    if (code === 'Escape' || code === 'KeyP') {
      this.togglePause();
      return;
    }

    if (code === 'KeyR') {
      this.startGame();
      return;
    }

    if (this.state.phase !== 'playing') return;

    if (code === 'ArrowLeft' || code === 'KeyA') {
      this.moveLane(-1);
    } else if (code === 'ArrowRight' || code === 'KeyD') {
      this.moveLane(1);
    } else if (code === 'ArrowUp' || code === 'KeyW') {
      this.triggerJump();
    } else if (code === 'Space') {
      const now = performance.now();
      if (now - this.lastJumpTapTime < 260) {
        this.triggerHoverboard();
      } else {
        this.triggerJump();
      }
      this.lastJumpTapTime = now;
    } else if (code === 'ArrowDown' || code === 'KeyS') {
      this.triggerRoll();
    } else if (code === 'KeyH' || code === 'KeyE') {
      this.triggerHoverboard();
    }
  };

  private handleBlur = (): void => {
    this.lastFrameTime = performance.now();
  };

  private handleTouchStart = (e: TouchEvent): void => {
    if (e.touches.length === 0) return;
    this.touchStartX = e.touches[0].clientX;
    this.touchStartY = e.touches[0].clientY;
  };

  private handleTouchEnd = (e: TouchEvent): void => {
    if (this.state.phase !== 'playing' || e.changedTouches.length === 0) return;
    const dx = e.changedTouches[0].clientX - this.touchStartX;
    const dy = e.changedTouches[0].clientY - this.touchStartY;
    const absX = Math.abs(dx);
    const absY = Math.abs(dy);
    if (Math.max(absX, absY) < 24) {
      const now = performance.now();
      if (now - this.lastJumpTapTime < 280) {
        this.triggerHoverboard();
      }
      this.lastJumpTapTime = now;
      return;
    }
    if (absX > absY) {
      this.moveLane(dx > 0 ? 1 : -1);
    } else {
      if (dy < 0) this.triggerJump();
      else this.triggerRoll();
    }
  };

  private handleResize(): void {
    if (this.disposed) return;
    const width = Math.max(320, this.container.clientWidth || window.innerWidth);
    const height = Math.max(240, this.container.clientHeight || window.innerHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.isTimeoutFrame) {
      window.clearTimeout(this.frameId);
    } else {
      window.cancelAnimationFrame(this.frameId);
    }
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('blur', this.handleBlur);
    this.renderer.domElement.removeEventListener('touchstart', this.handleTouchStart);
    this.renderer.domElement.removeEventListener('touchend', this.handleTouchEnd);
    this.resizeObserver.disconnect();
    this.vfx.dispose();
    this.textures.dispose();
    this.envRT.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
