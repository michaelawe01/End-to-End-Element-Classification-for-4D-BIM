import { useEffect, useRef } from "react";
import * as THREE from "three";
import * as OBC from "@thatopen/components";
import * as FRAGS from "@thatopen/fragments";
// Vite resolves this to a built asset URL (served locally, no CDN needed).
import fragmentsWorkerUrl from "@thatopen/fragments/worker?url";

interface Props {
  file: File | null;
  highlightGlobalIds: string[];
  onPick?: (globalId: string) => void;
}

interface SceneRefs {
  components: OBC.Components;
  world: OBC.SimpleWorld<OBC.SimpleScene, OBC.OrthoPerspectiveCamera, OBC.SimpleRenderer>;
  fragments: OBC.FragmentsManager;
  ready: Promise<void>;
  loadedFile: File | null;
  loadPromise: Promise<FRAGS.FragmentsModel> | null;
  model: FRAGS.FragmentsModel | null;
}

const HIGHLIGHT_MATERIAL: FRAGS.MaterialDefinition = {
  color: new THREE.Color(0xff7a1a),
  opacity: 1,
  transparent: false,
  renderedFaces: FRAGS.RenderedFaces.TWO,
};

export default function IfcViewer({ file, highlightGlobalIds, onPick }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const refs = useRef<SceneRefs | null>(null);
  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;

  // One-time scene setup. The wasm/worker config MUST finish (awaited, not
  // fire-and-forget) before any load() call, otherwise IfcLoader can fall
  // back to a mismatched default wasm build and throw a binding-arity error.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const components = new OBC.Components();
    const worlds = components.get(OBC.Worlds);
    const world = worlds.create<OBC.SimpleScene, OBC.OrthoPerspectiveCamera, OBC.SimpleRenderer>();

    world.scene = new OBC.SimpleScene(components);
    world.renderer = new OBC.SimpleRenderer(components, container);
    world.camera = new OBC.OrthoPerspectiveCamera(components);

    world.scene.setup();
    world.scene.three.background = new THREE.Color(0x12141a);

    components.init();

    const fragments = components.get(OBC.FragmentsManager);
    fragments.init(fragmentsWorkerUrl);

    world.camera.controls.addEventListener("rest", () => fragments.core.update(true));
    world.camera.controls.addEventListener("update", () => fragments.core.update());

    const ifcLoader = components.get(OBC.IfcLoader);
    const ready = ifcLoader
      .setup({ autoSetWasm: false, wasm: { path: "/wasm/", absolute: false } })
      .catch(console.error);

    refs.current = {
      components,
      world,
      fragments,
      ready,
      loadedFile: null,
      loadPromise: null,
      model: null,
    };

    // Click-to-pick: a plain click (not a camera-orbit drag) raycasts
    // against the loaded model and reports the hit element's GlobalId.
    const canvas = world.renderer.three.domElement;
    let downPos: { x: number; y: number } | null = null;

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = async (e: PointerEvent) => {
      if (!downPos) return;
      const dx = e.clientX - downPos.x;
      const dy = e.clientY - downPos.y;
      downPos = null;
      if (Math.hypot(dx, dy) > 4) return; // was a drag (orbit/pan), not a click

      const sceneRefs = refs.current;
      if (!sceneRefs || !sceneRefs.model || !onPickRef.current) return;

      const mouse = new THREE.Vector2(e.clientX, e.clientY);
      const result = await sceneRefs.fragments.raycast({
        camera: sceneRefs.world.camera.three,
        mouse,
        dom: canvas,
      });
      if (!result) return;

      const guids = await result.fragments.getGuidsByLocalIds([result.localId]);
      const guid = guids[0];
      if (guid) onPickRef.current(guid);
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointerup", onPointerUp);

    return () => {
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointerup", onPointerUp);
      components.dispose();
      refs.current = null;
    };
  }, []);

  // Load the selected File's bytes whenever it changes.
  useEffect(() => {
    let cancelled = false;

    async function loadModel() {
      const sceneRefs = refs.current;
      if (!sceneRefs || !file || sceneRefs.loadedFile === file) return;

      await sceneRefs.ready;
      if (cancelled || !refs.current) return;

      const buffer = await file.arrayBuffer();
      if (cancelled || !refs.current) return;

      if (refs.current.model) {
        refs.current.world.scene.three.remove(refs.current.model.object);
        await refs.current.fragments.core.disposeModel(refs.current.model.modelId);
        refs.current.model = null;
        refs.current.loadedFile = null;
      }

      const ifcLoader = refs.current.components.get(OBC.IfcLoader);
      const loadPromise = ifcLoader.load(new Uint8Array(buffer), true, file.name);
      refs.current.loadPromise = loadPromise;
      const model = await loadPromise;
      if (cancelled || !refs.current) return;

      refs.current.world.scene.three.add(model.object);
      model.useCamera(refs.current.world.camera.three);
      await refs.current.fragments.core.update(true);

      refs.current.model = model;
      refs.current.loadedFile = file;

      await refs.current.world.camera.fitToItems();
    }

    loadModel().catch(console.error);

    return () => {
      cancelled = true;
    };
  }, [file]);

  // Highlight the full set of elements for whichever class is currently
  // selected (or clear highlighting when the list is empty).
  useEffect(() => {
    let cancelled = false;

    async function highlight() {
      const sceneRefs = refs.current;
      if (!sceneRefs) return;

      // Wait for whichever load is in flight for this file, so a fast
      // class click right after upload doesn't race the initial load.
      if (sceneRefs.loadPromise && sceneRefs.loadedFile !== file) {
        await sceneRefs.loadPromise.catch(() => undefined);
      }
      if (cancelled || !refs.current || refs.current.loadedFile !== file) return;

      await refs.current.fragments.resetHighlight();
      if (cancelled || highlightGlobalIds.length === 0) return;

      const modelIdMap = await refs.current.fragments.guidsToModelIdMap(highlightGlobalIds);
      if (cancelled) return;

      await refs.current.fragments.highlight(HIGHLIGHT_MATERIAL, modelIdMap);
      await refs.current.world.camera.fitToItems(modelIdMap);
    }

    highlight().catch(console.error);
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file, highlightGlobalIds]);

  return <div ref={containerRef} style={{ width: "100%", height: "100%" }} />;
}
