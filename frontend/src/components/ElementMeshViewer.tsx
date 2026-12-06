import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { ElementMesh } from "../types";

interface Props {
  mesh: ElementMesh;
}

const VIEWER_BG_DARK = 0x12141a;
const VIEWER_BG_LIGHT = 0xffffff;

// Mirrors App.tsx's theme attribute, defaulting to light to match the
// app's own light-by-default CSS.
function viewerBackground(): THREE.Color {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return new THREE.Color(isDark ? VIEWER_BG_DARK : VIEWER_BG_LIGHT);
}

interface ViewerRefs {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  currentMesh: THREE.Mesh | null;
  currentWire: THREE.LineSegments | null;
}

export default function ElementMeshViewer({ mesh }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const refs = useRef<ViewerRefs | null>(null);

  // Mount-only: renderer/scene/camera/controls/animation loop are expensive
  // to create and tear down, so they're built exactly once per viewer
  // instance and reused across every element switch.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = viewerBackground();

    const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const resize = () => {
      const w = container.clientWidth || 1;
      const h = container.clientHeight || 1;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0xffffff, 0.6));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
    dirLight.position.set(5, 8, 5);
    scene.add(dirLight);
    scene.add(new THREE.GridHelper(10, 20, 0x444455, 0x2a2c35));

    camera.position.set(2, 2, 2);
    camera.lookAt(0, 0, 0);

    refs.current = { scene, camera, renderer, controls, currentMesh: null, currentWire: null };

    let frameId: number;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(container);

    // Keep the viewport background in sync with the app's light/dark toggle
    // (App.tsx flips <html data-theme> rather than remounting the viewer).
    const themeObserver = new MutationObserver(() => {
      scene.background = viewerBackground();
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      themeObserver.disconnect();
      controls.dispose();
      renderer.dispose();
      container.removeChild(renderer.domElement);
      refs.current = null;
    };
  }, []);

  // Swap just the geometry whenever the element (and therefore its mesh)
  // changes - no renderer/context churn.
  useEffect(() => {
    const r = refs.current;
    if (!r) return;

    if (r.currentMesh) {
      r.scene.remove(r.currentMesh);
      r.currentMesh.geometry.dispose();
      (r.currentMesh.material as THREE.Material).dispose();
      r.currentMesh = null;
    }
    if (r.currentWire) {
      r.scene.remove(r.currentWire);
      r.currentWire.geometry.dispose();
      (r.currentWire.material as THREE.Material).dispose();
      r.currentWire = null;
    }

    const verts = mesh.verts ?? [];
    const faces = mesh.faces ?? [];
    const normals = mesh.normals ?? [];
    if (verts.length === 0 || faces.length === 0) return;

    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(verts.length * 3);
    verts.forEach((v, i) => {
      positions[i * 3] = v[0];
      positions[i * 3 + 1] = v[2]; // IFC Z-up -> three.js Y-up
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

    if (normals.length === verts.length) {
      const normArr = new Float32Array(normals.length * 3);
      normals.forEach((n, i) => {
        normArr[i * 3] = n[0];
        normArr[i * 3 + 1] = n[2];
        normArr[i * 3 + 2] = -n[1];
      });
      geometry.setAttribute("normal", new THREE.BufferAttribute(normArr, 3));
    } else {
      geometry.computeVertexNormals();
    }

    const material = new THREE.MeshStandardMaterial({
      color: 0x6aa9ff,
      metalness: 0.05,
      roughness: 0.7,
      side: THREE.DoubleSide,
    });
    const solidMesh = new THREE.Mesh(geometry, material);
    r.scene.add(solidMesh);
    r.currentMesh = solidMesh;

    const wireGeo = new THREE.WireframeGeometry(geometry);
    const wireMat = new THREE.LineBasicMaterial({ color: 0x1a2a44, transparent: true, opacity: 0.4 });
    const wire = new THREE.LineSegments(wireGeo, wireMat);
    r.scene.add(wire);
    r.currentWire = wire;

    geometry.computeBoundingSphere();
    const sphere = geometry.boundingSphere;
    if (sphere) {
      const dist = Math.max(sphere.radius * 2.8, 0.5);
      r.camera.position.set(
        sphere.center.x + dist,
        sphere.center.y + dist * 0.8,
        sphere.center.z + dist
      );
      r.controls.target.copy(sphere.center);
      r.camera.lookAt(sphere.center);
      r.camera.updateProjectionMatrix();
    }
  }, [mesh]);

  return <div ref={containerRef} style={{ width: "100%", height: "100%" }} />;
}
