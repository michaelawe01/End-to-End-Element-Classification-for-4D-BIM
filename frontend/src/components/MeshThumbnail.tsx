import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "../api";
import type { ElementMesh } from "../types";

// A single shared offscreen renderer is reused to rasterize every thumbnail,
// one at a time. Creating a live WebGLRenderer per table row (there can be
// hundreds) would blow past the browser's WebGL context limit; this keeps
// exactly one context alive regardless of table size.
let sharedRenderer: THREE.WebGLRenderer | null = null;
const THUMB_SIZE = 160;

function getSharedRenderer(): THREE.WebGLRenderer {
  if (!sharedRenderer) {
    sharedRenderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    sharedRenderer.setSize(THUMB_SIZE, THUMB_SIZE);
  }
  return sharedRenderer;
}

function renderThumbnail(mesh: ElementMesh): string | null {
  const verts = mesh.verts ?? [];
  const faces = mesh.faces ?? [];
  if (verts.length === 0 || faces.length === 0) return null;

  const renderer = getSharedRenderer();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x12141a);
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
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
}

export default function MeshThumbnail({ labelKey }: Props) {
  const [dataUrl, setDataUrl] = useState<string | null>(thumbnailCache.get(labelKey) ?? null);
  const [error, setError] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const visibleRef = useRef(false);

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
              const url = renderThumbnail(mesh);
              if (url) {
                thumbnailCache.set(labelKey, url);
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
  }, [labelKey, dataUrl]);

  return (
    <div ref={containerRef} className="mesh-thumb">
      {dataUrl ? (
        <img src={dataUrl} alt="" width={48} height={48} />
      ) : error ? (
        <span className="mesh-thumb-error">—</span>
      ) : (
        <span className="mesh-thumb-loading" />
      )}
    </div>
  );
}
