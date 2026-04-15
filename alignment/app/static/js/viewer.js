/**
 * Shared Three.js tooth mesh viewer for ToothGenNet Alignment.
 *
 * Usage:
 *   import { ToothViewer, COLORS } from '/static/js/viewer.js';
 *   const viewer = new ToothViewer('canvas-container');
 *   viewer.addObject('template', { vertices, faces }, { color: COLORS.template, opacity: 0.35 });
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Manuscript-matching colors
export const COLORS = {
    template:     0x2196F3,   // Blue
    raw:          0x9E9E9E,   // Grey
    preprocessed: 0x4CAF50,   // Green
    aligned:      0xF44336,   // Red
    source:       0xF39C12,   // Yellow/orange
    target:       0x3498DB,   // Blue (alias)
};

export const DEFAULT_OPACITIES = {
    template: 0.35,
    raw: 0.6,
    preprocessed: 0.25,
    aligned: 0.7,
};

export class ToothViewer {
    constructor(containerId, options = {}) {
        this.container = document.getElementById(containerId);
        if (!this.container) throw new Error('Container not found: ' + containerId);

        this.objects = new Map();  // name -> { mesh, data, options }
        this.planes = {};

        this._initScene(options);
        this._initLights();
        if (options.showAxes !== false) this._initAxes(options.axesSize || 0.5);
        if (options.showPlanes) this._initPlanes();
        this._initControls();
        this._startAnimation();

        window.addEventListener('resize', () => this.resize());
    }

    // ── Scene setup ──────────────────────────────────────────────

    _initScene(options) {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(options.background || 0xe8e8e8);

        const w = this.container.clientWidth;
        const h = this.container.clientHeight;

        this.camera = new THREE.PerspectiveCamera(60, w / h, 0.01, 100);
        const pos = options.cameraPosition || [0.8, 0.8, 0.8];
        this.camera.position.set(pos[0], pos[1], pos[2]);

        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(w, h);
        this.renderer.setPixelRatio(window.devicePixelRatio);
        this.container.appendChild(this.renderer.domElement);
    }

    _initLights() {
        this.scene.add(new THREE.AmbientLight(0xffffff, 0.6));
        const dir1 = new THREE.DirectionalLight(0xffffff, 0.8);
        dir1.position.set(5, 5, 5);
        this.scene.add(dir1);
        const dir2 = new THREE.DirectionalLight(0xffffff, 0.4);
        dir2.position.set(-5, -5, -5);
        this.scene.add(dir2);
    }

    _initAxes(size) {
        this.scene.add(new THREE.AxesHelper(size));
    }

    _initPlanes() {
        const size = 1, opacity = 0.2;
        const makePlane = (color, rotation) => {
            const geo = new THREE.PlaneGeometry(size, size);
            const mat = new THREE.MeshBasicMaterial({
                color, transparent: true, opacity, side: THREE.DoubleSide
            });
            const mesh = new THREE.Mesh(geo, mat);
            if (rotation) {
                if (rotation.x) mesh.rotation.x = rotation.x;
                if (rotation.y) mesh.rotation.y = rotation.y;
            }
            mesh.visible = false;
            this.scene.add(mesh);
            return mesh;
        };
        this.planes.xy = makePlane(0xff0000, {});
        this.planes.xz = makePlane(0x00ff00, { x: Math.PI / 2 });
        this.planes.yz = makePlane(0x0000ff, { y: Math.PI / 2 });
    }

    _initControls() {
        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.1;
        this.controls.target.set(0, 0, 0);
    }

    _startAnimation() {
        const animate = () => {
            requestAnimationFrame(animate);
            this.controls.update();
            this.renderer.render(this.scene, this.camera);
        };
        animate();
    }

    // ── Object management ────────────────────────────────────────

    /**
     * Add a mesh or point cloud to the scene.
     * @param {string} name - Unique object name
     * @param {object} data - { vertices: number[], faces?: number[], points?: number[] }
     * @param {object} opts - { color, opacity, mode: 'mesh'|'points', visible }
     */
    addObject(name, data, opts = {}) {
        this.removeObject(name);

        const color = opts.color || 0xcccccc;
        const opacity = opts.opacity !== undefined ? opts.opacity : 0.85;
        const useMesh = (opts.mode || 'mesh') === 'mesh';
        const visible = opts.visible !== undefined ? opts.visible : true;

        const mesh = this._createMesh(data, color, useMesh, opacity);
        mesh.visible = visible;
        this.scene.add(mesh);
        this.objects.set(name, { mesh, data, options: { color, opacity, mode: useMesh ? 'mesh' : 'points', visible } });
        return mesh;
    }

    removeObject(name) {
        const entry = this.objects.get(name);
        if (!entry) return;
        this.scene.remove(entry.mesh);
        if (entry.mesh.geometry) entry.mesh.geometry.dispose();
        if (entry.mesh.material) entry.mesh.material.dispose();
        this.objects.delete(name);
    }

    clearAll() {
        for (const name of [...this.objects.keys()]) {
            this.removeObject(name);
        }
    }

    getObjectNames() {
        return [...this.objects.keys()];
    }

    setObjectVisible(name, visible) {
        const entry = this.objects.get(name);
        if (entry) {
            entry.mesh.visible = visible;
            entry.options.visible = visible;
        }
    }

    setObjectOpacity(name, opacity) {
        const entry = this.objects.get(name);
        if (!entry) return;
        entry.options.opacity = opacity;
        this._rebuildObject(name);
    }

    setObjectColor(name, color) {
        const entry = this.objects.get(name);
        if (!entry) return;
        entry.options.color = typeof color === 'string' ? parseInt(color.replace('#', ''), 16) : color;
        this._rebuildObject(name);
    }

    setObjectMode(name, mode) {
        const entry = this.objects.get(name);
        if (!entry) return;
        entry.options.mode = mode;
        this._rebuildObject(name);
    }

    _rebuildObject(name) {
        const entry = this.objects.get(name);
        if (!entry) return;
        const { data, options } = entry;
        this.removeObject(name);
        this.addObject(name, data, options);
    }

    _createMesh(data, color, useMesh, opacity) {
        const vertices = new Float32Array(data.vertices);
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));

        if (useMesh && data.faces && data.faces.length > 0) {
            geometry.setIndex(data.faces);
            geometry.computeVertexNormals();
            return new THREE.Mesh(geometry, new THREE.MeshPhongMaterial({
                color, flatShading: true, side: THREE.DoubleSide,
                transparent: true, opacity,
                depthWrite: opacity >= 0.99,
            }));
        } else {
            const pts = data.points && data.points.length > 0
                ? new Float32Array(data.points) : vertices;
            const ptGeo = new THREE.BufferGeometry();
            ptGeo.setAttribute('position', new THREE.BufferAttribute(pts, 3));
            return new THREE.Points(ptGeo, new THREE.PointsMaterial({
                color, size: 0.003, opacity, transparent: true,
                depthWrite: opacity >= 0.99,
            }));
        }
    }

    // ── Camera ───────────────────────────────────────────────────

    resetCamera() { this.setView('iso'); }

    setView(preset) {
        const views = {
            iso:   [0.8, 0.8, 0.8],
            front: [0, 0, 1],
            top:   [0, 1, 0],
            side:  [1, 0, 0],
        };
        const pos = views[preset] || views.iso;
        this.camera.position.set(pos[0], pos[1], pos[2]);
        this.controls.target.set(0, 0, 0);
        this.controls.update();
    }

    // ── Planes ───────────────────────────────────────────────────

    setPlaneVisible(plane, visible) {
        if (this.planes[plane]) this.planes[plane].visible = visible;
    }

    // ── Resize ───────────────────────────────────────────────────

    resize() {
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    // ── Utilities ────────────────────────────────────────────────

    /**
     * Compute vertex statistics for info panel.
     */
    static computeStats(vertices) {
        const n = vertices.length / 3;
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        let sumX = 0, sumY = 0, sumZ = 0;

        for (let i = 0; i < n; i++) {
            const x = vertices[i*3], y = vertices[i*3+1], z = vertices[i*3+2];
            minX = Math.min(minX, x); maxX = Math.max(maxX, x);
            minY = Math.min(minY, y); maxY = Math.max(maxY, y);
            minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
            sumX += x; sumY += y; sumZ += z;
        }

        const fmt = (v) => v.toFixed(3);
        return {
            nVerts: n,
            min: [minX, minY, minZ],
            max: [maxX, maxY, maxZ],
            centroid: [sumX/n, sumY/n, sumZ/n],
            span: [maxX-minX, maxY-minY, maxZ-minZ],
            minStr: fmt(minX) + ', ' + fmt(minY) + ', ' + fmt(minZ),
            maxStr: fmt(maxX) + ', ' + fmt(maxY) + ', ' + fmt(maxZ),
            centroidStr: fmt(sumX/n) + ', ' + fmt(sumY/n) + ', ' + fmt(sumZ/n),
            spanStr: fmt(maxX-minX) + ', ' + fmt(maxY-minY) + ', ' + fmt(maxZ-minZ),
        };
    }

    /**
     * Compute approximate Chamfer distance between two flat vertex arrays.
     */
    static chamferDistance(verts1, verts2) {
        const n1 = verts1.length / 3;
        const n2 = verts2.length / 3;
        const step1 = Math.max(1, Math.floor(n1 / 1000));
        const step2 = Math.max(1, Math.floor(n2 / 1000));

        let sum1to2 = 0, count1 = 0;
        for (let i = 0; i < n1; i += step1) {
            const x1 = verts1[i*3], y1 = verts1[i*3+1], z1 = verts1[i*3+2];
            let minDist = Infinity;
            for (let j = 0; j < n2; j += step2) {
                const dx = x1 - verts2[j*3], dy = y1 - verts2[j*3+1], dz = z1 - verts2[j*3+2];
                minDist = Math.min(minDist, dx*dx + dy*dy + dz*dz);
            }
            sum1to2 += minDist;
            count1++;
        }

        let sum2to1 = 0, count2 = 0;
        for (let i = 0; i < n2; i += step2) {
            const x2 = verts2[i*3], y2 = verts2[i*3+1], z2 = verts2[i*3+2];
            let minDist = Infinity;
            for (let j = 0; j < n1; j += step1) {
                const dx = x2 - verts1[j*3], dy = y2 - verts1[j*3+1], dz = z2 - verts1[j*3+2];
                minDist = Math.min(minDist, dx*dx + dy*dy + dz*dz);
            }
            sum2to1 += minDist;
            count2++;
        }

        return (sum1to2 / count1 + sum2to1 / count2) / 2;
    }
}
