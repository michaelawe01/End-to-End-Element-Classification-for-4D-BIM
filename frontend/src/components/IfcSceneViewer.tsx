import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import * as OBC from "@thatopen/components";
import * as FRAGS from "@thatopen/fragments";
// Vite resolves this to a built asset URL (served locally, no CDN needed).
import fragmentsWorkerUrl from "@thatopen/fragments/worker?url";
import { api } from "../api";

// Ctrl/Cmd-click adds the clicked element to the current multi-selection;
// Shift-click removes it (only meaningful if it's already selected); a
// plain click replaces the selection with a single pick, same as before.
export type PickMode = "replace" | "add" | "remove";

interface Props {
  modelId: number;
  highlightGlobalId: string | null;
  onPick?: (globalId: string, mode: PickMode) => void;
  selectedGlobalIds?: string[];
  onBoxSelect?: (globalIds: string[]) => void;
  // Box-select candidate pool. A fragments model's local IDs span every
  // express entity (property sets, materials, relationships, ...), not just
  // classifiable IfcElement instances - many of those collapse to
  // degenerate/co-located bounding boxes that would otherwise spuriously
  // match a drag rectangle. Restricting to the backend's known element
  // GlobalIds (via getLocalIdsByGuids) keeps the selection test correct.
  candidateGlobalIds?: string[];
  // Offered in the right-click menu whenever selectedGlobalIds.length >= 2.
  onMergeSelected?: (globalIds: string[]) => void;
}

interface AllBoxes {
  localIds: number[];
  boxes: THREE.Box3[];
}

interface SceneRefs {
  components: OBC.Components;
  world: OBC.SimpleWorld<OBC.SimpleScene, OBC.OrthoPerspectiveCamera, OBC.SimpleRenderer>;
  fragments: OBC.FragmentsManager;
  ready: Promise<void>;
  loadedModelId: number | null;
  loadPromise: Promise<FRAGS.FragmentsModel> | null;
  model: FRAGS.FragmentsModel | null;
  allBoxesPromise: Promise<AllBoxes> | null;
}

const VIEWER_BG_DARK = 0x12141a;
const VIEWER_BG_LIGHT = 0xffffff;

// Mirrors App.tsx's theme attribute, defaulting to light to match the
// app's own light-by-default CSS when this runs before App's own
// data-theme effect has landed (child effects fire before parent ones).
function viewerBackground(): THREE.Color {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return new THREE.Color(isDark ? VIEWER_BG_DARK : VIEWER_BG_LIGHT);
}

const HIGHLIGHT_MATERIAL: FRAGS.MaterialDefinition = {
  color: new THREE.Color(0xff7a1a),
  opacity: 1,
  transparent: false,
  renderedFaces: FRAGS.RenderedFaces.TWO,
};

const SELECTION_MATERIAL: FRAGS.MaterialDefinition = {
  color: new THREE.Color(0x4ad2ff),
  opacity: 1,
  transparent: false,
  renderedFaces: FRAGS.RenderedFaces.TWO,
};

const DRAG_THRESHOLD = 4;

interface ScreenRect {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

function projectBoxToScreen(box: THREE.Box3, camera: THREE.Camera, width: number, height: number): ScreenRect {
  const corners = [
    [box.min.x, box.min.y, box.min.z], [box.min.x, box.min.y, box.max.z],
    [box.min.x, box.max.y, box.min.z], [box.min.x, box.max.y, box.max.z],
    [box.max.x, box.min.y, box.min.z], [box.max.x, box.min.y, box.max.z],
    [box.max.x, box.max.y, box.min.z], [box.max.x, box.max.y, box.max.z],
  ];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const v = new THREE.Vector3();
  for (const [x, y, z] of corners) {
    v.set(x, y, z).project(camera);
    const sx = (v.x * 0.5 + 0.5) * width;
    const sy = (1 - (v.y * 0.5 + 0.5)) * height;
    if (sx < minX) minX = sx;
    if (sx > maxX) maxX = sx;
    if (sy < minY) minY = sy;
    if (sy > maxY) maxY = sy;
  }
  return { minX, minY, maxX, maxY };
}

function rectContains(outer: ScreenRect, inner: ScreenRect): boolean {
  return inner.minX >= outer.minX && inner.maxX <= outer.maxX && inner.minY >= outer.minY && inner.maxY <= outer.maxY;
}

function rectIntersects(a: ScreenRect, b: ScreenRect): boolean {
  return !(a.maxX < b.minX || a.minX > b.maxX || a.maxY < b.minY || a.minY > b.maxY);
}

export default function IfcSceneViewer({
  modelId, highlightGlobalId, onPick, selectedGlobalIds, onBoxSelect, candidateGlobalIds, onMergeSelected,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const dragRectRef = useRef<HTMLDivElement>(null);
  const refs = useRef<SceneRefs | null>(null);
  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  const candidateGlobalIdsRef = useRef(candidateGlobalIds);
  candidateGlobalIdsRef.current = candidateGlobalIds;
  const onBoxSelectRef = useRef(onBoxSelect);
  onBoxSelectRef.current = onBoxSelect;
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; localId: number } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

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
    world.renderer.showLogo = false;
    world.camera = new OBC.OrthoPerspectiveCamera(components);

    world.scene.setup();
    world.scene.three.background = viewerBackground();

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
      loadedModelId: null,
      loadPromise: null,
      model: null,
      allBoxesPromise: null,
    };

    // Click-to-pick: a plain click (not a camera-orbit drag) raycasts
    // against the loaded model and reports the hit element's GlobalId.
    const canvas = world.renderer.three.domElement;
    let downPos: { x: number; y: number } | null = null;

    // Right-button box/window select: a click-and-hold-drag draws a
    // selection rectangle instead of panning the camera (its default
    // binding, see camera-controls' ACTION.TRUCK) - camera input is
    // suspended for the duration of the press via setUserInput so a drag
    // can't fight with an in-flight pan. Coordinates are canvas-relative so
    // they line up directly with the projected element boxes below.
    let rightDownPos: { x: number; y: number } | null = null;
    let isRightDragging = false;
    let suppressNextContextMenu = false;

    const setDragRectVisible = (visible: boolean) => {
      if (dragRectRef.current) dragRectRef.current.style.display = visible ? "block" : "none";
    };

    const updateDragRectStyle = (x0: number, y0: number, x1: number, y1: number) => {
      const el = dragRectRef.current;
      if (!el) return;
      el.style.left = `${Math.min(x0, x1)}px`;
      el.style.top = `${Math.min(y0, y1)}px`;
      el.style.width = `${Math.abs(x1 - x0)}px`;
      el.style.height = `${Math.abs(y1 - y0)}px`;
      el.style.display = "block";
      const isWindowMode = x1 >= x0;
      el.classList.toggle("window-mode", isWindowMode);
      el.classList.toggle("crossing-mode", !isWindowMode);
    };

    async function getAllBoxes(sceneRefs: SceneRefs): Promise<AllBoxes> {
      if (!sceneRefs.allBoxesPromise) {
        sceneRefs.allBoxesPromise = (async () => {
          const model = sceneRefs.model;
          const candidates = candidateGlobalIdsRef.current;
          if (!model || !candidates || candidates.length === 0) return { localIds: [], boxes: [] };
          const rawIds = await model.getLocalIdsByGuids(candidates);
          const localIds = rawIds.filter((id): id is number => id !== null);
          const boxes = await model.getBoxes(localIds);
          return { localIds, boxes };
        })();
      }
      return sceneRefs.allBoxesPromise;
    }

    const onPointerDown = (e: PointerEvent) => {
      if (e.button === 2) {
        const rect = canvas.getBoundingClientRect();
        rightDownPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        isRightDragging = false;
        canvas.setPointerCapture(e.pointerId);
        refs.current?.world.camera.setUserInput(false);
        return;
      }
      if (e.button === 0) {
        downPos = { x: e.clientX, y: e.clientY };
      }
    };

    const onPointerMoveForSelect = (e: PointerEvent) => {
      if (!rightDownPos) return;
      const rect = canvas.getBoundingClientRect();
      const x1 = e.clientX - rect.left;
      const y1 = e.clientY - rect.top;
      const dx = x1 - rightDownPos.x;
      const dy = y1 - rightDownPos.y;
      if (!isRightDragging && Math.hypot(dx, dy) > DRAG_THRESHOLD) {
        isRightDragging = true;
      }
      if (isRightDragging) {
        updateDragRectStyle(rightDownPos.x, rightDownPos.y, x1, y1);
      }
    };

    const onPointerUp = async (e: PointerEvent) => {
      if (e.button === 2) {
        refs.current?.world.camera.setUserInput(true);
        if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        setDragRectVisible(false);
        const start = rightDownPos;
        rightDownPos = null;
        if (!start || !isRightDragging) {
          isRightDragging = false;
          return; // a plain right-click - let contextmenu open Hide/Isolate
        }
        isRightDragging = false;
        suppressNextContextMenu = true;

        const sceneRefs = refs.current;
        if (!sceneRefs || !sceneRefs.model || !onBoxSelectRef.current) return;

        const rect = canvas.getBoundingClientRect();
        const end = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        const { localIds, boxes } = await getAllBoxes(sceneRefs);
        if (localIds.length === 0) {
          onBoxSelectRef.current([]);
          return;
        }

        const dragRect: ScreenRect = {
          minX: Math.min(start.x, end.x), maxX: Math.max(start.x, end.x),
          minY: Math.min(start.y, end.y), maxY: Math.max(start.y, end.y),
        };
        const isWindowMode = end.x >= start.x;
        const camera = sceneRefs.world.camera.three;
        const selectedLocalIds: number[] = [];
        for (let i = 0; i < localIds.length; i++) {
          const screenBox = projectBoxToScreen(boxes[i], camera, rect.width, rect.height);
          const qualifies = isWindowMode ? rectContains(dragRect, screenBox) : rectIntersects(dragRect, screenBox);
          if (qualifies) selectedLocalIds.push(localIds[i]);
        }

        if (selectedLocalIds.length === 0) {
          onBoxSelectRef.current([]);
          return;
        }
        const guids = await sceneRefs.model.getGuidsByLocalIds(selectedLocalIds);
        onBoxSelectRef.current(guids.filter((g): g is string => g !== null));
        return;
      }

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
      if (!guid) return;
      // metaKey covers Cmd on macOS, where Ctrl is conventionally reserved
      // for the OS/browser rather than app-level multi-select.
      const mode: PickMode = e.shiftKey ? "remove" : e.ctrlKey || e.metaKey ? "add" : "replace";
      onPickRef.current(guid, mode);
    };

    // Right-click (no drag): raycast at the click point and open a small
    // context menu (Hide / Isolate / Show all) for whatever element was
    // under the cursor, instead of the browser's native menu. Suppressed
    // when the same gesture was actually a box-select drag (above).
    const onContextMenu = async (e: MouseEvent) => {
      e.preventDefault();
      if (suppressNextContextMenu) {
        suppressNextContextMenu = false;
        return;
      }
      const sceneRefs = refs.current;
      if (!sceneRefs || !sceneRefs.model) return;

      const mouse = new THREE.Vector2(e.clientX, e.clientY);
      const result = await sceneRefs.fragments.raycast({
        camera: sceneRefs.world.camera.three,
        mouse,
        dom: canvas,
      });
      setContextMenu(result ? { x: e.clientX, y: e.clientY, localId: result.localId } : null);
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMoveForSelect);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("contextmenu", onContextMenu);

    // Keep the viewport background in sync with the app's light/dark toggle
    // (App.tsx flips <html data-theme> rather than remounting the viewer).
    const themeObserver = new MutationObserver(() => {
      world.scene.three.background = viewerBackground();
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    return () => {
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMoveForSelect);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("contextmenu", onContextMenu);
      themeObserver.disconnect();
      components.dispose();
      refs.current = null;
    };
  }, []);

  // Invalidate the cached box-select candidate set whenever it changes (not
  // just on model load) - e.g. ClassifyPage refetches it per model.id, so
  // this mostly fires once per model, but staying correct if that ever
  // changes is cheap.
  useEffect(() => {
    if (refs.current) refs.current.allBoxesPromise = null;
  }, [candidateGlobalIds]);

  // Close the context menu on any left-click elsewhere, Escape, or when the
  // model being viewed changes.
  useEffect(() => {
    if (!contextMenu) return;
    const close = () => setContextMenu(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("pointerdown", close);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("keydown", onKey);
    };
  }, [contextMenu]);

  useEffect(() => {
    setContextMenu(null);
  }, [modelId]);

  async function hideElement(localId: number) {
    const sceneRefs = refs.current;
    if (!sceneRefs?.model) return;
    await sceneRefs.model.setVisible([localId], false);
    await sceneRefs.fragments.core.update(true);
  }

  async function isolateElement(localId: number) {
    const sceneRefs = refs.current;
    if (!sceneRefs?.model) return;
    await sceneRefs.model.setVisible(undefined, false);
    await sceneRefs.model.setVisible([localId], true);
    await sceneRefs.fragments.core.update(true);
  }

  async function hideSelected(guids: string[]) {
    const sceneRefs = refs.current;
    if (!sceneRefs?.model) return;
    const rawIds = await sceneRefs.model.getLocalIdsByGuids(guids);
    const localIds = rawIds.filter((id): id is number => id !== null);
    await sceneRefs.model.setVisible(localIds, false);
    await sceneRefs.fragments.core.update(true);
  }

  async function isolateSelected(guids: string[]) {
    const sceneRefs = refs.current;
    if (!sceneRefs?.model) return;
    const rawIds = await sceneRefs.model.getLocalIdsByGuids(guids);
    const localIds = rawIds.filter((id): id is number => id !== null);
    await sceneRefs.model.setVisible(undefined, false);
    await sceneRefs.model.setVisible(localIds, true);
    await sceneRefs.fragments.core.update(true);
  }

  async function showAllElements() {
    const sceneRefs = refs.current;
    if (!sceneRefs?.model) return;
    await sceneRefs.model.resetVisible();
    await sceneRefs.fragments.core.update(true);
  }

  // Load the requested model's IFC bytes whenever modelId changes.
  useEffect(() => {
    let cancelled = false;

    async function loadModel() {
      const sceneRefs = refs.current;
      if (!sceneRefs || sceneRefs.loadedModelId === modelId) return;

      setLoadError(null);
      await sceneRefs.ready;
      if (cancelled || !refs.current) return;

      const res = await fetch(api.modelFileUrl(modelId));
      if (!res.ok) {
        let detail = `Failed to load model file (HTTP ${res.status})`;
        try {
          detail = (await res.json()).detail ?? detail;
        } catch {
          /* not json */
        }
        if (!cancelled) setLoadError(detail);
        return;
      }
      const buffer = await res.arrayBuffer();
      if (cancelled || !refs.current) return;

      if (refs.current.model) {
        refs.current.world.scene.three.remove(refs.current.model.object);
        await refs.current.fragments.core.disposeModel(refs.current.model.modelId);
        refs.current.model = null;
        refs.current.loadedModelId = null;
      }

      const ifcLoader = refs.current.components.get(OBC.IfcLoader);
      const loadPromise = ifcLoader.load(new Uint8Array(buffer), true, `model-${modelId}`);
      refs.current.loadPromise = loadPromise;
      const model = await loadPromise;
      if (cancelled || !refs.current) return;

      refs.current.world.scene.three.add(model.object);
      model.useCamera(refs.current.world.camera.three);
      await refs.current.fragments.core.update(true);

      refs.current.model = model;
      refs.current.loadedModelId = modelId;
      refs.current.allBoxesPromise = null; // recomputed lazily on first box-select of this model

      await refs.current.world.camera.fitToItems();
    }

    loadModel().catch(console.error);

    return () => {
      cancelled = true;
    };
  }, [modelId]);

  // Highlight the group (box-select batch, or every element in the active
  // scope) and the single current traversal element together, not one
  // instead of the other - a scope is active for the whole duration of
  // normal Prev/Next traversal, so if the group highlight replaced the
  // per-element one, the viewer would stop tracking which element you're
  // actually on (the mesh viewer still would, since it's driven
  // independently by currentGlobalId - that mismatch is exactly the
  // "disconnect" this fixes). The current element is highlighted last, so
  // its color wins over the group color for that one element.
  useEffect(() => {
    let cancelled = false;
    const hasGroup = (selectedGlobalIds?.length ?? 0) > 0;

    async function highlight() {
      const sceneRefs = refs.current;
      if (!sceneRefs) return;

      // Wait for whichever load is in flight for this model, so a fast
      // element switch right after upload doesn't race the initial load.
      if (sceneRefs.loadPromise && sceneRefs.loadedModelId !== modelId) {
        await sceneRefs.loadPromise.catch(() => undefined);
      }
      if (cancelled || !refs.current || refs.current.loadedModelId !== modelId) return;

      await refs.current.fragments.resetHighlight();
      if (cancelled) return;

      if (hasGroup) {
        const groupMap = await refs.current.fragments.guidsToModelIdMap(selectedGlobalIds!);
        if (cancelled) return;
        await refs.current.fragments.highlight(SELECTION_MATERIAL, groupMap);
        if (cancelled) return;
      }

      if (!highlightGlobalId) return;
      const modelIdMap = await refs.current.fragments.guidsToModelIdMap([highlightGlobalId]);
      if (cancelled) return;

      await refs.current.fragments.highlight(HIGHLIGHT_MATERIAL, modelIdMap);
      await refs.current.world.camera.fitToItems(modelIdMap);
    }

    highlight().catch(console.error);
    return () => {
      cancelled = true;
    };
  }, [modelId, highlightGlobalId, selectedGlobalIds]);

  return (
    <>
      <div ref={containerRef} style={{ width: "100%", height: "100%", position: "relative" }}>
        <div ref={dragRectRef} className="box-select-rect" style={{ display: "none" }} />
        {loadError && <div className="viewer-load-error">{loadError}</div>}
      </div>
      {contextMenu && (
        <div
          className="viewer-context-menu"
          style={{ left: contextMenu.x, top: contextMenu.y }}
          onPointerDown={(e) => e.stopPropagation()}
        >
          {/* A right-click with an active multi-selection (shift-click, box-,
              or cross-select) operates on the whole selection, not just
              whatever happens to be under the cursor - that's what "hide/
              isolate multiple selected items" means. */}
          {(selectedGlobalIds?.length ?? 0) > 0 ? (
            <>
              <button onClick={() => { hideSelected(selectedGlobalIds!); setContextMenu(null); }}>
                Hide selected ({selectedGlobalIds!.length})
              </button>
              <button onClick={() => { isolateSelected(selectedGlobalIds!); setContextMenu(null); }}>
                Isolate selected ({selectedGlobalIds!.length})
              </button>
              <button onClick={() => { showAllElements(); setContextMenu(null); }}>
                Show all
              </button>
              {selectedGlobalIds!.length >= 2 && onMergeSelected && (
                <button onClick={() => { onMergeSelected(selectedGlobalIds!); setContextMenu(null); }}>
                  Merge selected ({selectedGlobalIds!.length})
                </button>
              )}
            </>
          ) : (
            <>
              <button onClick={() => { hideElement(contextMenu.localId); setContextMenu(null); }}>
                Hide element
              </button>
              <button onClick={() => { isolateElement(contextMenu.localId); setContextMenu(null); }}>
                Isolate element
              </button>
              <button onClick={() => { showAllElements(); setContextMenu(null); }}>
                Show all
              </button>
            </>
          )}
        </div>
      )}
    </>
  );
}
