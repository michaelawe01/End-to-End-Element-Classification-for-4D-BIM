import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "../api";
import type { ElementMesh } from "../types";

// A single shared offscreen renderer is reused to rasterize every thumbnail,
// one at a time. Creating a live WebGLRenderer per table/grid cell (there can
// be hundreds) would blow past the browser's WebGL context limit; this keeps
// exactly one context alive regardless of how many thumbnails are on screen.
let sharedRenderer: THREE.WebGLRenderer | null = null;

function getSharedRenderer(): THREE.WebGLRenderer {
  if (!sharedRenderer) {
    sharedRenderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  }
  return sharedRenderer;
}

export type ThumbBackground = "dark" | "light";

const BACKGROUND_COLOR: Record<ThumbBackground, number> = {
  dark: 0x12141a,
  light: 0xffffff,
};

function renderThumbnail(mesh: ElementMesh, background: ThumbBackground, size: number): string | null {
  const verts = mesh.verts ?? [];
  const faces = mesh.faces ?? [];
  if (verts.length === 0 || faces.length === 0) return null;

  const renderer = getSharedRenderer();
  renderer.setSize(size, size);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BACKGROUND_COLOR[background]);
  // A light backdrop needs less ambient fill and a softer key light, or the
  // pale surface blows out and the shape reads flat.
  scene.add(new THREE.AmbientLight(0xffffff, background === "light" ? 0.55 : 0.7));
  const dirLight = new THREE.DirectionalLight(0xffffff, background === "light" ? 0.85 : 1.0);
  dirLight.position.set(5, 8, 5);
  scene.add(dirLight);

  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);

  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(verts.length * 3);
  verts.forEach((v, i) => {
    positions[i * 3] = v[0];
    positions[i * 3 + 1] = v[2];
    positions[i * 3 + 2] = -v[1];
  });
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));

  const indices = new Uint32Array(faces.length * 3);
  faces.forEach((f, i) => {
    indices[i * 3] = f[0];
    indices[i * 3 + 1] = f[1];
    indices[i * 3 + 2] = f[2];
  });
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({ color: 0x6aa9ff, side: THREE.DoubleSide });
  const solidMesh = new THREE.Mesh(geometry, material);
  scene.add(solidMesh);

  geometry.computeBoundingSphere();
  const sphere = geometry.boundingSphere;
  if (sphere) {
    const dist = Math.max(sphere.radius * 2.8, 0.5);
    camera.position.set(sphere.center.x + dist, sphere.center.y + dist * 0.8, sphere.center.z + dist);
    camera.lookAt(sphere.center);
  }

  renderer.render(scene, camera);
  const dataUrl = renderer.domElement.toDataURL("image/png");

  geometry.dispose();
  material.dispose();
  scene.clear();

  return dataUrl;
}

const thumbnailCache = new Map<string, string>();

interface Props {
  labelKey: string;
  // size is always the resolution the mesh is rasterized at (canvas pixels),
  // independent of how big it's actually displayed on screen.
  size?: number;
  background?: ThumbBackground;
  // When true, the thumbnail fills 100% of its parent box (e.g. a square
  // grid tile whose size comes from CSS/layout) instead of being a fixed
  // `size`x`size` box itself - that fixed-box behavior is correct for the
  // review table (every row is literally 48x48) but was wrong for the
  // gallery grid: a tile smaller than `size` (e.g. the "small" density)
  // clipped the fixed-size render instead of scaling it down.
  fill?: boolean;
}

export default function MeshThumbnail({ labelKey, size = 48, background = "dark", fill = false }: Props) {
  const cacheKey = `${labelKey}|${background}|${size}`;
  const [dataUrl, setDataUrl] = useState<string | null>(thumbnailCache.get(cacheKey) ?? null);
  const [error, setError] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const visibleRef = useRef(false);

  // The same element can be asked for at a different size/background (e.g.
  // the review table vs. the gallery grid) - re-check the cache and reset
  // the "already requested" guard whenever the cache key itself changes,
  // instead of only on mount.
  useEffect(() => {
    setDataUrl(thumbnailCache.get(cacheKey) ?? null);
    setError(false);
    visibleRef.current = false;
  }, [cacheKey]);

  useEffect(() => {
    if (dataUrl) return;
    const el = containerRef.current;
    if (!el) return;

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting && !visibleRef.current) {
          visibleRef.current = true;
          api
            .labelMesh(labelKey)
            .then((mesh) => {
              const url = renderThumbnail(mesh, background, size);
              if (url) {
                thumbnailCache.set(cacheKey, url);
                setDataUrl(url);
              } else {
                setError(true);
              }
            })
            .catch(() => setError(true));
          observer.disconnect();
        }
      },
      { rootMargin: "200px" }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [cacheKey, labelKey, background, size, dataUrl]);

  return (
    <div
      ref={containerRef}
      className="mesh-thumb"
      style={fill ? { width: "100%", height: "100%" } : { width: size, height: size }}
    >
      {dataUrl ? (
        <img src={dataUrl} alt="" {...(fill ? {} : { width: size, height: size })} />
      ) : error ? (
        <span className="mesh-thumb-error">—</span>
      ) : (
        <span className="mesh-thumb-loading" />
      )}
    </div>
  );
}
