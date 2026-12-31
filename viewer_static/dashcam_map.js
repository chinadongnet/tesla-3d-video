/**
 * TeslaCam Interactive 2D / 2.5D Map Picker (`viewer_static/dashcam_map.js`)
 *
 * Zero-dependency Web Mercator slippy-tile + clustered marker map engine designed
 * specifically for TeslaCam GCJ-02 event selection (`SavedClips` / `SentryClips` /
 * cached 3D & NeuralSRender worlds).
 *
 * Features:
 *   - 3 basemap styles via local cached tile proxy (`/api/map_tile`):
 *       'dark' (Tesla FSD midnight navigation), 'sat' (satellite + labels), 'std' (daylight)
 *   - Smooth 2D / 2.5D perspective tabletop "Map Model" toggle with exact closed-form
 *     screen-to-plane inverse projection so mouse zoom, drag, and marker clicks stay pixel-exact
 *   - Screen-space hierarchical clustering + co-located event stack picker
 *   - Chronological road-trip trajectory polyline overlay
 *   - Hover thumbnail preview + right-side event inspector with direct 3D/NSR/Raw launch
 */
(function (global) {
  'use strict';

  const TILE_SIZE = 256;
  const MIN_ZOOM = 4.0;
  const MAX_ZOOM = 18.0;
  const PERSP = 1150;
  const TILT_25D_DEG = 32;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function escHtml(s) {
    return String(s || '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function lonToWorldX(lon, z) {
    return ((lon + 180.0) / 360.0) * TILE_SIZE * Math.pow(2, z);
  }

  function latToWorldY(lat, z) {
    const s = Math.sin(clamp(lat, -85.0511, 85.0511) * Math.PI / 180.0);
    return (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * TILE_SIZE * Math.pow(2, z);
  }

  function worldToLon(wx, z) {
    return (wx / (TILE_SIZE * Math.pow(2, z))) * 360.0 - 180.0;
  }

  function worldToLat(wy, z) {
    const n = Math.PI - (2 * Math.PI * wy) / (TILE_SIZE * Math.pow(2, z));
    return (180.0 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
  }

  class TeslaCamMapPicker {
    constructor(opts) {
      this.overlayEl = opts.overlayEl;
      this.viewportEl = opts.viewportEl;
      this.planeEl = opts.planeEl;
      this.tileCanvas = opts.tileCanvas;
      this.overlayCanvas = opts.overlayCanvas;
      this.markerLayer = opts.markerLayer;
      this.hoverCardEl = opts.hoverCardEl;
      this.inspectorEl = opts.inspectorEl;
      this.statusEl = opts.statusEl;
      this.coordEl = opts.coordEl;
      this.regionBarEl = opts.regionBarEl;

      this.getActiveClipId = opts.getActiveClipId || (() => 'default_jiaoda');
      this.getActiveClipPrefix = opts.getActiveClipPrefix || (() => '');
      this.onLaunchSegment = opts.onLaunchSegment || (() => {});
      this.onOpenCached = opts.onOpenCached || (() => {});
      this.onSwitchToList = opts.onSwitchToList || (() => {});

      this.tileCtx = this.tileCanvas.getContext('2d');
      this.ovCtx = this.overlayCanvas.getContext('2d');

      // Camera / View state (default: Beijing metro)
      this.centerLat = 40.04;
      this.centerLon = 116.43;
      this.zoom = 10.6;
      this.styleMode = 'dark'; // 'dark' | 'sat' | 'std'
      this.is25D = true;       // 2.5D tabletop map model enabled by default!
      this.showRoute = true;
      this.activeCat = 'all';  // 'all' | 'cached' | 'saved' | 'sentry'
      this.searchQuery = '';

      // Plane geometry (updated on resize / tilt switch)
      this.vpW = 1280;
      this.vpH = 720;
      this.planeW = 1280;
      this.planeH = 720;

      // Data
      this.allEvents = [];
      this.geoEvents = [];
      this.filteredEvents = [];
      this.clusters = [];
      this.selectedGroup = null; // array of events at selected location
      this.selectedEvent = null;
      this.hoveredId = null;

      // Tile cache: key -> { img, status: 'loading'|'ok'|'err', ts }
      this.tiles = new Map();
      this.MAX_TILES = 420;

      // Smooth animation state (flyTo)
      this.anim = null;
      this.rafId = 0;
      this.needsRedraw = true;
      this.needsMarkers = true;
      this.isVisible = false;
      this.hasAutoFitted = false;

      // Pointer drag state
      this.drag = null;

      this._bindEvents();
      this._updateTiltClass();
      this.resize();
    }

    setVisible(vis) {
      this.isVisible = !!vis;
      if (this.isVisible) {
        this.resize();
        this.needsRedraw = true;
        this.needsMarkers = true;
        if (!this.rafId) this._loop();
      } else {
        this.hideHover();
      }
    }

    setEvents(events) {
      this.allEvents = Array.isArray(events) ? events : [];
      this.geoEvents = this.allEvents.filter(e => e && e.has_geo && typeof e.lat === 'number' && typeof e.lon === 'number');
      this._buildRegionChips();
      this.applyFilter(!this.hasAutoFitted);
      if (this.geoEvents.length > 0 && !this.hasAutoFitted) {
        this.hasAutoFitted = true;
        // Prefer fitting Beijing metro if >60% events are in Beijing, else fit all
        const bj = this.geoEvents.filter(e => e.city === '北京');
        if (bj.length >= 3 && bj.length / this.geoEvents.length > 0.5) {
          this.fitEvents(bj, false);
        } else {
          this.fitEvents(this.geoEvents, false);
        }
      }
    }

    setStyleMode(mode) {
      this.styleMode = mode;
      this.tileCanvas.classList.toggle('style_dark', mode === 'dark');
      this.needsRedraw = true;
    }

    set25D(enabled) {
      this.is25D = !!enabled;
      this._updateTiltClass();
      this.resize();
      this.needsRedraw = true;
      this.needsMarkers = true;
    }

    setShowRoute(enabled) {
      this.showRoute = !!enabled;
      this.needsRedraw = true;
    }

    setCategory(cat) {
      this.activeCat = cat || 'all';
      this.applyFilter(true);
    }

    setSearch(q) {
      this.searchQuery = String(q || '').trim().toLowerCase();
      this.applyFilter(this.searchQuery.length > 0);
    }

    _updateTiltClass() {
      this.planeEl.classList.toggle('tilted_25d', this.is25D);
      this.viewportEl.classList.toggle('tilted_25d', this.is25D);
      this.tileCanvas.classList.toggle('style_dark', this.styleMode === 'dark');
    }

    resize() {
      const rect = this.viewportEl.getBoundingClientRect();
      this.vpW = Math.max(320, Math.round(rect.width || window.innerWidth));
      this.vpH = Math.max(240, Math.round(rect.height || (window.innerHeight - 60)));

      // Oversize inner plane when tilted so corners never expose dark edges!
      const scaleW = this.is25D ? 1.48 : 1.0;
      const scaleH = this.is25D ? 1.72 : 1.0;
      this.planeW = Math.ceil(this.vpW * scaleW);
      this.planeH = Math.ceil(this.vpH * scaleH);

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.planeEl.style.width = this.planeW + 'px';
      this.planeEl.style.height = this.planeH + 'px';
      this.planeEl.style.left = Math.round((this.vpW - this.planeW) * 0.5) + 'px';
      this.planeEl.style.top = Math.round((this.vpH - this.planeH) * 0.5) + 'px';

      for (const cv of [this.tileCanvas, this.overlayCanvas]) {
        cv.width = Math.round(this.planeW * dpr);
        cv.height = Math.round(this.planeH * dpr);
        cv.style.width = this.planeW + 'px';
        cv.style.height = this.planeH + 'px';
      }
      this.tileCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.ovCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      this.needsRedraw = true;
      this.needsMarkers = true;
    }

    _screenToPlaneDelta(sx, sy) {
      // sx, sy are relative to viewport center
      if (!this.is25D) return { px: sx, py: sy };
      const rad = TILT_25D_DEG * Math.PI / 180.0;
      const ca = Math.cos(rad);
      const sa = Math.sin(rad);
      const denom = Math.max(140.0, PERSP * ca + sy * sa);
      const py = (sy * PERSP) / denom;
      const px = sx * (PERSP - py * sa) / PERSP;
      return { px, py };
    }

    _latLonToPlane(lat, lon) {
      const cx = lonToWorldX(this.centerLon, this.zoom);
      const cy = latToWorldY(this.centerLat, this.zoom);
      const wx = lonToWorldX(lon, this.zoom);
      const wy = latToWorldY(lat, this.zoom);
      return {
        x: this.planeW * 0.5 + (wx - cx),
        y: this.planeH * 0.5 + (wy - cy)
      };
    }

    _planeDeltaToLatLon(px, py) {
      const cx = lonToWorldX(this.centerLon, this.zoom);
      const cy = latToWorldY(this.centerLat, this.zoom);
      return {
        lat: worldToLat(cy + py, this.zoom),
        lon: worldToLon(cx + px, this.zoom)
      };
    }

    flyTo(lat, lon, targetZoom, durationMs = 520) {
      const tz = clamp(targetZoom, MIN_ZOOM, MAX_ZOOM);
      this.anim = {
        t0: performance.now(),
        dur: Math.max(120, durationMs),
        lat0: this.centerLat,
        lon0: this.centerLon,
        z0: this.zoom,
        lat1: clamp(lat, -82, 82),
        lon1: clamp(lon, -180, 180),
        z1: tz
      };
      this.needsRedraw = true;
    }

    zoomBy(dz, anchorClientX, anchorClientY) {
      this.anim = null;
      const rect = this.viewportEl.getBoundingClientRect();
      const sx = (anchorClientX != null ? (anchorClientX - rect.left) : rect.width * 0.5) - rect.width * 0.5;
      const sy = (anchorClientY != null ? (anchorClientY - rect.top) : rect.height * 0.5) - rect.height * 0.5;
      const { px, py } = this._screenToPlaneDelta(sx, sy);
      const before = this._planeDeltaToLatLon(px, py);

      this.zoom = clamp(this.zoom + dz, MIN_ZOOM, MAX_ZOOM);

      const newWx = lonToWorldX(before.lon, this.zoom);
      const newWy = latToWorldY(before.lat, this.zoom);
      this.centerLon = clamp(worldToLon(newWx - px, this.zoom), -180, 180);
      this.centerLat = clamp(worldToLat(newWy - py, this.zoom), -82, 82);

      this.needsRedraw = true;
      this.needsMarkers = true;
    }

    fitEvents(list, animate = true) {
      const pts = (list || []).filter(e => e && e.has_geo);
      if (!pts.length) return;
      if (pts.length === 1) {
        if (animate) this.flyTo(pts[0].lat, pts[0].lon, 15.2, 480);
        else { this.centerLat = pts[0].lat; this.centerLon = pts[0].lon; this.zoom = 15.2; this.needsRedraw = true; this.needsMarkers = true; }
        return;
      }
      let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
      for (const e of pts) {
        if (e.lat < minLat) minLat = e.lat;
        if (e.lat > maxLat) maxLat = e.lat;
        if (e.lon < minLon) minLon = e.lon;
        if (e.lon > maxLon) maxLon = e.lon;
      }
      const cLat = (minLat + maxLat) * 0.5;
      const cLon = (minLon + maxLon) * 0.5;
      const padW = Math.max(220, this.vpW - (this.selectedEvent ? 460 : 180));
      const padH = Math.max(180, this.vpH - 180);

      // Compute optimal zoom in Web Mercator space
      const wxSpan = Math.max(1e-6, (maxLon - minLon) / 360.0);
      const wy0 = latToWorldY(maxLat, 0) / TILE_SIZE;
      const wy1 = latToWorldY(minLat, 0) / TILE_SIZE;
      const wySpan = Math.max(1e-6, Math.abs(wy1 - wy0));
      const zx = Math.log2(padW / (TILE_SIZE * wxSpan));
      const zy = Math.log2(padH / (TILE_SIZE * wySpan));
      const tz = clamp(Math.min(zx, zy) - 0.15, 5.2, 16.0);

      if (animate) {
        this.flyTo(cLat, cLon, tz, 540);
      } else {
        this.anim = null;
        this.centerLat = cLat;
        this.centerLon = cLon;
        this.zoom = tz;
        this.needsRedraw = true;
        this.needsMarkers = true;
      }
    }

    focusCurrentClip() {
      const cur = this.geoEvents.find(e => this._isCurrentEvent(e));
      if (cur) {
        this.flyTo(cur.lat, cur.lon, 15.2, 560);
        this.selectEventGroup([cur], cur);
      } else if (this.filteredEvents.length) {
        this.fitEvents(this.filteredEvents, true);
      }
    }

    _isCurrentEvent(ev) {
      const cid = this.getActiveClipId();
      const cpref = (this.getActiveClipPrefix() || '').toLowerCase();
      return (ev.segments || []).some(s =>
        (s.cached && s.cached.clip_id === cid) ||
        (cpref && s.prefix && s.prefix.toLowerCase() === cpref)
      );
    }

    _buildRegionChips() {
      if (!this.regionBarEl) return;
      const cached = this.geoEvents.filter(e => e.has_cached);
      const bj = this.geoEvents.filter(e => e.city === '北京');
      const trip = this.geoEvents.filter(e => e.city && e.city !== '北京');
      const chips = [
        { id: 'all', lbl: `🧭 全部轨迹 (${this.geoEvents.length})`, fn: () => this.fitEvents(this.filteredEvents.length ? this.filteredEvents : this.geoEvents, true) },
      ];
      if (cached.length) {
        chips.push({ id: 'cached', lbl: `🌟 已建3D (${cached.length})`, fn: () => this.fitEvents(cached, true) });
      }
      if (bj.length) {
        chips.push({ id: 'bj', lbl: `🏙️ 北京 (${bj.length})`, fn: () => this.fitEvents(bj, true) });
      }
      if (trip.length) {
        chips.push({ id: 'trip', lbl: `🛣️ 跨城长途 (${trip.length})`, fn: () => this.fitEvents(trip, true) });
      }
      chips.push({ id: 'cur', lbl: '📍 定位当前场景', fn: () => this.focusCurrentClip() });

      this.regionBarEl.innerHTML = '';
      for (const ch of chips) {
        const btn = document.createElement('button');
        btn.className = 'mp_qbtn';
        btn.textContent = ch.lbl;
        btn.onclick = ch.fn;
        this.regionBarEl.appendChild(btn);
      }
    }

    applyFilter(autoFit) {
      const q = this.searchQuery;
      this.filteredEvents = this.geoEvents.filter(ev => {
        if (this.activeCat === 'cached' && !ev.has_cached) return false;
        if (this.activeCat === 'saved' && ev.category !== 'saved' && ev.category !== 'custom') return false;
        if (this.activeCat === 'sentry' && ev.category !== 'sentry') return false;
        if (q) {
          const hay = `${ev.title} ${ev.city} ${ev.street} ${ev.folder_name} ${ev.reason} ${ev.timestamp}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      this._updateStatusBar();
      this.needsRedraw = true;
      this.needsMarkers = true;
      if (autoFit && this.filteredEvents.length > 0) {
        this.fitEvents(this.filteredEvents, true);
      }
    }

    _updateStatusBar() {
      if (!this.statusEl) return;
      const ungeo = this.allEvents.length - this.geoEvents.length;
      const cachedCnt = this.filteredEvents.filter(e => e.has_cached).length;
      const savedCnt = this.filteredEvents.filter(e => e.category === 'saved' || e.category === 'custom').length;
      const sentryCnt = this.filteredEvents.filter(e => e.category === 'sentry').length;
      let html = `地图显示 <b>${this.filteredEvents.length}</b> 组定位事件 (🌟3D缓存 ${cachedCnt} · 📌驾驶 ${savedCnt} · 🛡️哨兵 ${sentryCnt})`;
      if (ungeo > 0) {
        html += ` &nbsp;|&nbsp; <span style="color:#94a3b8">无坐标事件 ${ungeo} 组 (Recent循环录像等)</span> <a href="#" id="mp_open_list_link" style="color:#38bdf8;text-decoration:none;font-weight:700">列表查看 →</a>`;
      }
      this.statusEl.innerHTML = html;
      const lnk = document.getElementById('mp_open_list_link');
      if (lnk) {
        lnk.onclick = (e) => { e.preventDefault(); this.onSwitchToList(); };
      }
    }

    _bindEvents() {
      const vp = this.viewportEl;

      vp.addEventListener('pointerdown', e => {
        if (e.target.closest('.mp_pin') || e.target.closest('.mp_cluster') || e.target.closest('#map_inspector') || e.target.closest('.mp_ctrl_box')) {
          return;
        }
        this.anim = null;
        vp.setPointerCapture(e.pointerId);
        this.drag = {
          id: e.pointerId,
          x: e.clientX,
          y: e.clientY,
          downX: e.clientX,
          downY: e.clientY,
          moved: false
        };
        vp.classList.add('grabbing');
      });

      vp.addEventListener('pointermove', e => {
        // Update cursor coordinate readout
        const rect = vp.getBoundingClientRect();
        const sx = (e.clientX - rect.left) - rect.width * 0.5;
        const sy = (e.clientY - rect.top) - rect.height * 0.5;
        const { px, py } = this._screenToPlaneDelta(sx, sy);
        const ll = this._planeDeltaToLatLon(px, py);
        if (this.coordEl && Number.isFinite(ll.lat) && Number.isFinite(ll.lon)) {
          this.coordEl.textContent = `${ll.lat.toFixed(4)}°N, ${ll.lon.toFixed(4)}°E  ·  Z${this.zoom.toFixed(1)}  ·  GCJ-02`;
        }

        if (!this.drag || e.pointerId !== this.drag.id) return;
        const dx = e.clientX - this.drag.x;
        const dy = e.clientY - this.drag.y;
        if (Math.hypot(e.clientX - this.drag.downX, e.clientY - this.drag.downY) > 4) {
          this.drag.moved = true;
          this.hideHover();
        }
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;

        const tiltScaleY = this.is25D ? (1.0 / Math.cos(TILT_25D_DEG * Math.PI / 180.0)) : 1.0;
        const cx = lonToWorldX(this.centerLon, this.zoom);
        const cy = latToWorldY(this.centerLat, this.zoom);
        this.centerLon = clamp(worldToLon(cx - dx, this.zoom), -180, 180);
        this.centerLat = clamp(worldToLat(cy - dy * tiltScaleY, this.zoom), -82, 82);
        this.needsRedraw = true;
        this.needsMarkers = true;
      });

      const endDrag = (e) => {
        if (!this.drag || e.pointerId !== this.drag.id) return;
        this.drag = null;
        vp.classList.remove('grabbing');
      };
      vp.addEventListener('pointerup', endDrag);
      vp.addEventListener('pointercancel', endDrag);

      vp.addEventListener('wheel', e => {
        if (e.target.closest('#map_inspector')) return;
        e.preventDefault();
        const dz = e.deltaY > 0 ? -0.45 : 0.45;
        this.zoomBy(dz, e.clientX, e.clientY);
      }, { passive: false });

      vp.addEventListener('dblclick', e => {
        if (e.target.closest('.mp_pin') || e.target.closest('.mp_cluster') || e.target.closest('#map_inspector')) return;
        this.zoomBy(1.2, e.clientX, e.clientY);
      });

      window.addEventListener('resize', () => {
        if (this.isVisible) this.resize();
      });
    }

    _getTile(style, z, x, y) {
      const n = 1 << z;
      if (y < 0 || y >= n) return null;
      const wx = ((x % n) + n) % n;
      const key = `${style}/${z}/${wx}/${y}`;
      let entry = this.tiles.get(key);
      if (entry) {
        entry.ts = performance.now();
        return entry;
      }
      if (this.tiles.size >= this.MAX_TILES) {
        // Evict oldest 60 tiles
        const arr = Array.from(this.tiles.entries()).sort((a, b) => a[1].ts - b[1].ts);
        for (let i = 0; i < 60 && i < arr.length; i++) this.tiles.delete(arr[i][0]);
      }
      const img = new Image();
      entry = { img, status: 'loading', ts: performance.now() };
      this.tiles.set(key, entry);
      img.onload = () => {
        entry.status = 'ok';
        this.needsRedraw = true;
      };
      img.onerror = () => {
        entry.status = 'err';
        this.needsRedraw = true;
      };
      img.src = `/api/map_tile?style=${style}&z=${z}&x=${wx}&y=${y}`;
      return entry;
    }

    _drawLayerTiles(style, tileZ, scale, cx, cy, drawGridFallback, allowFetch) {
      const ctx = this.tileCtx;
      const n = 1 << tileZ;
      const halfW = this.planeW * 0.5;
      const halfH = this.planeH * 0.5;
      const cxTile = lonToWorldX(this.centerLon, tileZ);
      const cyTile = latToWorldY(this.centerLat, tileZ);
      const pxTile = TILE_SIZE * scale;

      const x0 = Math.floor((cxTile - halfW / scale) / TILE_SIZE);
      const x1 = Math.floor((cxTile + halfW / scale) / TILE_SIZE);
      const y0 = Math.max(0, Math.floor((cyTile - halfH / scale) / TILE_SIZE));
      const y1 = Math.min(n - 1, Math.floor((cyTile + halfH / scale) / TILE_SIZE));

      for (let ty = y0; ty <= y1; ty++) {
        for (let tx = x0; tx <= x1; tx++) {
          const dx = Math.floor(halfW + (tx * TILE_SIZE - cxTile) * scale);
          const dy = Math.floor(halfH + (ty * TILE_SIZE - cyTile) * scale);
          const dw = Math.ceil(pxTile) + 1;
          const dh = Math.ceil(pxTile) + 1;

          const wx = ((tx % n) + n) % n;
          const key = `${style}/${tileZ}/${wx}/${ty}`;
          const entry = allowFetch ? this._getTile(style, tileZ, tx, ty) : this.tiles.get(key);
          if (entry && entry.status === 'ok') {
            ctx.drawImage(entry.img, dx, dy, dw, dh);
            continue;
          }
          // Try ancestor tile (up to 8 levels up) for zero-flicker progressive zoom across huge flyTo jumps!
          let drawnParent = false;
          for (let dz = 1; dz <= 8 && tileZ - dz >= MIN_ZOOM; dz++) {
            const pz = tileZ - dz;
            const f = 1 << dz;
            const ptx = Math.floor(wx / f);
            const pty = Math.floor(ty / f);
            const pEntry = this.tiles.get(`${style}/${pz}/${ptx}/${pty}`);
            if (pEntry && pEntry.status === 'ok') {
              const subW = TILE_SIZE / f;
              const sx = (wx - ptx * f) * subW;
              const sy = (ty - pty * f) * subW;
              ctx.drawImage(pEntry.img, sx, sy, subW, subW, dx, dy, dw, dh);
              drawnParent = true;
              break;
            }
          }
          if (!drawnParent && drawGridFallback) {
            // Note: in 'dark' mode the tileCanvas has CSS invert(94%), so pre-invert light tones become deep midnight dark!
            ctx.fillStyle = this.styleMode === 'sat' ? '#0d1522' : '#eaeff5';
            ctx.fillRect(dx, dy, dw, dh);
            ctx.strokeStyle = this.styleMode === 'sat' ? 'rgba(56,189,248,0.12)' : 'rgba(120,140,170,0.18)';
            ctx.lineWidth = 1;
            ctx.strokeRect(dx + 0.5, dy + 0.5, dw - 1, dh - 1);
          }
        }
      }
    }

    _renderCanvas(now) {
      const ctx = this.tileCtx;
      ctx.clearRect(0, 0, this.planeW, this.planeH);
      ctx.fillStyle = this.styleMode === 'sat' ? '#0b1220' : '#eaeff5';
      ctx.fillRect(0, 0, this.planeW, this.planeH);

      const tileZ = clamp(Math.round(this.zoom), MIN_ZOOM, MAX_ZOOM);
      const scale = Math.pow(2, this.zoom - tileZ);
      const cx = lonToWorldX(this.centerLon, this.zoom);
      const cy = latToWorldY(this.centerLat, this.zoom);
      const allowFetch = !this.anim;

      if (this.styleMode === 'sat') {
        this._drawLayerTiles('sat', tileZ, scale, cx, cy, true, allowFetch);
        this._drawLayerTiles('lbl', tileZ, scale, cx, cy, false, allowFetch);
      } else {
        this._drawLayerTiles('std', tileZ, scale, cx, cy, true, allowFetch);
      }

      // Render Vector Overlay (Chronological Road-Trip Route + Pulse Halo + Glow)
      const octx = this.ovCtx;
      octx.clearRect(0, 0, this.planeW, this.planeH);

      // 1) Chronological route connecting driving SavedClips (breaks when consecutive points > 300km apart)
      if (this.showRoute) {
        const routeEvs = this.filteredEvents
          .filter(e => e.category !== 'sentry')
          .slice()
          .sort((a, b) => String(a.folder_name || '').localeCompare(String(b.folder_name || '')));
        if (routeEvs.length >= 2) {
          octx.save();
          // Outer soft glow
          octx.lineCap = 'round';
          octx.lineJoin = 'round';
          const drawSegs = (strokeStyle, lineWidth, dash) => {
            octx.strokeStyle = strokeStyle;
            octx.lineWidth = lineWidth;
            octx.setLineDash(dash || []);
            octx.beginPath();
            let prev = null;
            for (const ev of routeEvs) {
              const p = this._latLonToPlane(ev.lat, ev.lon);
              if (prev) {
                const dDeg = Math.hypot(ev.lat - prev.lat, ev.lon - prev.lon);
                const dPx = Math.hypot(p.x - prev.x, p.y - prev.y);
                if (dDeg < 3.5 && dPx > 6) {
                  octx.moveTo(prev.x, prev.y);
                  octx.lineTo(p.x, p.y);
                }
              }
              prev = { x: p.x, y: p.y, lat: ev.lat, lon: ev.lon };
            }
            octx.stroke();
          };
          drawSegs('rgba(56, 189, 248, 0.22)', 6.0, []);
          drawSegs('rgba(56, 189, 248, 0.78)', 2.2, [8, 6]);
          octx.restore();
        }
      }

      // 2) Pulsing radar ring under currently playing scene & selected event!
      const pulsePhase = ((now || performance.now()) * 0.0014) % 1.0;
      for (const ev of this.filteredEvents) {
        const isCur = this._isCurrentEvent(ev);
        const isSel = this.selectedEvent && this.selectedEvent.event_id === ev.event_id;
        if (!isCur && !isSel) continue;
        const p = this._latLonToPlane(ev.lat, ev.lon);
        if (p.x < -80 || p.x > this.planeW + 80 || p.y < -80 || p.y > this.planeH + 80) continue;
        const r1 = 10 + pulsePhase * 34;
        const a1 = (1.0 - pulsePhase) * 0.72;
        octx.save();
        octx.beginPath();
        octx.arc(p.x, p.y, r1, 0, Math.PI * 2);
        octx.strokeStyle = isCur ? `rgba(52, 211, 153, ${a1.toFixed(3)})` : `rgba(56, 189, 248, ${a1.toFixed(3)})`;
        octx.lineWidth = 2.6;
        octx.stroke();
        octx.beginPath();
        octx.arc(p.x, p.y, 9, 0, Math.PI * 2);
        octx.fillStyle = isCur ? 'rgba(16, 185, 129, 0.30)' : 'rgba(56, 189, 248, 0.28)';
        octx.fill();
        octx.restore();
      }
    }

    _rebuildMarkers() {
      const evs = this.filteredEvents;
      const radiusPx = this.zoom >= 16.5 ? 24 : (this.zoom >= 13.5 ? 36 : 44);
      const margin = 90;

      // Sort priority so current & cached & saved events anchor clusters cleanly
      const ranked = evs.map(ev => {
        const p = this._latLonToPlane(ev.lat, ev.lon);
        const isCur = this._isCurrentEvent(ev);
        const pri = (isCur ? 1000 : 0) + (ev.has_cached ? 100 : 0) + (ev.category !== 'sentry' ? 10 : 0);
        return { ev, x: p.x, y: p.y, isCur, pri };
      }).filter(it => it.x >= -margin && it.x <= this.planeW + margin && it.y >= -margin && it.y <= this.planeH + margin);

      ranked.sort((a, b) => b.pri - a.pri);

      const clusters = [];
      for (const it of ranked) {
        let joined = null;
        for (const cl of clusters) {
          if (Math.hypot(it.x - cl.x, it.y - cl.y) <= radiusPx) {
            joined = cl;
            break;
          }
        }
        if (joined) {
          joined.items.push(it);
          if (it.isCur) joined.hasCur = true;
          if (it.ev.has_cached) joined.cachedCount++;
          if (it.ev.category !== 'sentry') joined.savedCount++;
          else joined.sentryCount++;
        } else {
          clusters.push({
            x: it.x,
            y: it.y,
            items: [it],
            hasCur: it.isCur,
            cachedCount: it.ev.has_cached ? 1 : 0,
            savedCount: it.ev.category !== 'sentry' ? 1 : 0,
            sentryCount: it.ev.category === 'sentry' ? 1 : 0
          });
        }
      }

      this.clusters = clusters;
      const frag = document.createDocumentFragment();
      const showLabels = this.zoom >= 10.2;

      for (const cl of clusters) {
        if (cl.items.length === 1) {
          const { ev, isCur } = cl.items[0];
          const isSel = this.selectedEvent && this.selectedEvent.event_id === ev.event_id;
          const isCached = !!ev.has_cached;
          const isSentry = ev.category === 'sentry';
          const el = document.createElement('div');
          let cls = 'mp_pin';
          if (isCur) cls += ' is_cur';
          else if (isCached) cls += ' is_cached';
          else if (isSentry) cls += ' is_sentry';
          else cls += ' is_saved';
          if (isSel) cls += ' is_sel';
          el.className = cls;
          el.style.left = Math.round(cl.x) + 'px';
          el.style.top = Math.round(cl.y) + 'px';

          const icon = isCur ? '▶' : (isCached ? '★' : (isSentry ? '🛡' : '●'));
          const shortTitle = ev.street || ev.city || ev.title;
          const showLbl = isCur || isSel || (isCached && showLabels) || (!isSentry && this.zoom >= 12.6);
          el.innerHTML =
            `<div class="mp_pin_head"><span>${icon}</span></div>` +
            `<div class="mp_pin_stem"></div>` +
            (showLbl ? `<div class="mp_pin_lbl">${escHtml(shortTitle)}</div>` : '');

          el.addEventListener('pointerenter', (e) => this.showHover(ev, e.clientX, e.clientY));
          el.addEventListener('pointerleave', () => this.hideHover());
          el.addEventListener('click', (e) => {
            e.stopPropagation();
            this.hideHover();
            this.selectEventGroup([ev], ev);
            if (this.zoom < 13.8) this.flyTo(ev.lat, ev.lon, Math.max(this.zoom, 14.0), 420);
          });
          frag.appendChild(el);
        } else {
          // Cluster bubble
          const el = document.createElement('div');
          const hasSel = this.selectedEvent && cl.items.some(it => it.ev.event_id === this.selectedEvent.event_id);
          let cls = 'mp_cluster';
          if (cl.hasCur) cls += ' is_cur';
          else if (cl.cachedCount > 0) cls += ' is_cached';
          else if (cl.savedCount > 0) cls += ' is_saved';
          else cls += ' is_sentry';
          if (hasSel) cls += ' is_sel';
          el.className = cls;
          el.style.left = Math.round(cl.x) + 'px';
          el.style.top = Math.round(cl.y) + 'px';

          const sz = clamp(32 + Math.round(Math.log2(cl.items.length) * 5), 32, 54);
          el.style.setProperty('--csz', sz + 'px');
          const topEv = cl.items[0].ev;
          const badgeSub = cl.cachedCount > 0 ? `🌟${cl.cachedCount}` : '';
          el.innerHTML =
            `<div class="mp_cl_ring"><span class="mp_cl_num">${cl.items.length}</span>` +
            (badgeSub ? `<span class="mp_cl_sub">${badgeSub}</span>` : '') +
            `</div>` +
            `<div class="mp_pin_stem"></div>` +
            (showLabels ? `<div class="mp_pin_lbl">${escHtml(topEv.street || topEv.city || topEv.title)} 等</div>` : '');

          el.addEventListener('pointerenter', (e) => this.showClusterHover(cl, e.clientX, e.clientY));
          el.addEventListener('pointerleave', () => this.hideHover());
          el.addEventListener('click', (e) => {
            e.stopPropagation();
            this.hideHover();
            // Compute coordinate spread inside cluster
            let minLa = 90, maxLa = -90, minLo = 180, maxLo = -180;
            const grpEvs = cl.items.map(it => it.ev);
            for (const ge of grpEvs) {
              if (ge.lat < minLa) minLa = ge.lat;
              if (ge.lat > maxLa) maxLa = ge.lat;
              if (ge.lon < minLo) minLo = ge.lon;
              if (ge.lon > maxLo) maxLo = ge.lon;
            }
            const spread = Math.hypot(maxLa - minLa, maxLo - minLo);
            if (spread > 0.0018 && this.zoom < 16.2) {
              this.fitEvents(grpEvs, true);
            } else {
              // Co-located spot or deep zoom -> open group stack in inspector!
              this.selectEventGroup(grpEvs, grpEvs[0]);
              this.flyTo((minLa + maxLa) * 0.5, (minLo + maxLo) * 0.5, Math.max(this.zoom, 15.2), 400);
            }
          });
          frag.appendChild(el);
        }
      }

      this.markerLayer.innerHTML = '';
      this.markerLayer.appendChild(frag);
    }

    showHover(ev, clientX, clientY) {
      if (!this.hoverCardEl || this.drag) return;
      const recSeg = ev.segments[ev.recommended_idx] || ev.segments[0];
      const thumb = ev.has_thumb
        ? `<img class="mp_hv_img" src="/api/thumb?path=${encodeURIComponent(ev.thumb_path)}" alt="">`
        : `<div class="mp_hv_img mp_hv_ph">🎥</div>`;
      const bdg = (recSeg && recSeg.cached)
        ? `<span class="mp_hv_bdg">${escHtml(recSeg.cached.label)}</span>`
        : `<span class="mp_hv_bdg raw">${escHtml(ev.reason)}</span>`;
      this.hoverCardEl.innerHTML =
        `${thumb}<div class="mp_hv_txt">` +
        `<div class="mp_hv_t">${escHtml(ev.title)}</div>` +
        `<div class="mp_hv_m">🕒 ${escHtml(ev.timestamp)}</div>` +
        `<div>${bdg}</div>` +
        `</div>`;
      this._positionHover(clientX, clientY);
      this.hoverCardEl.style.display = 'flex';
    }

    showClusterHover(cl, clientX, clientY) {
      if (!this.hoverCardEl || this.drag) return;
      const streets = Array.from(new Set(cl.items.map(it => it.ev.street || it.ev.city || it.ev.title))).slice(0, 4);
      this.hoverCardEl.innerHTML =
        `<div class="mp_hv_txt">` +
        `<div class="mp_hv_t">📍 聚集区域 · 共 ${cl.items.length} 组录像</div>` +
        `<div class="mp_hv_m">🌟 3D缓存: ${cl.cachedCount} · 📌 驾驶: ${cl.savedCount} · 🛡️ 哨兵: ${cl.sentryCount}</div>` +
        `<div class="mp_hv_m" style="color:#bae6fd">${escHtml(streets.join('、'))}${cl.items.length > streets.length ? ' ...' : ''}</div>` +
        `<div style="font-size:11px;color:#7dd3fc;margin-top:2px">点击放大展开或查看同点列表</div>` +
        `</div>`;
      this._positionHover(clientX, clientY);
      this.hoverCardEl.style.display = 'flex';
    }

    _positionHover(cx, cy) {
      const rect = this.viewportEl.getBoundingClientRect();
      let lx = cx - rect.left + 16;
      let ly = cy - rect.top - 18;
      if (lx + 275 > rect.width) lx = Math.max(12, cx - rect.left - 285);
      if (ly + 110 > rect.height) ly = Math.max(12, rect.height - 120);
      if (ly < 10) ly = 10;
      this.hoverCardEl.style.left = Math.round(lx) + 'px';
      this.hoverCardEl.style.top = Math.round(ly) + 'px';
    }

    hideHover() {
      if (this.hoverCardEl) this.hoverCardEl.style.display = 'none';
    }

    selectEventGroup(group, activeEv) {
      this.selectedGroup = group && group.length ? group : null;
      this.selectedEvent = activeEv || (this.selectedGroup ? this.selectedGroup[0] : null);
      this._renderInspector();
      this.needsRedraw = true;
      this.needsMarkers = true;
    }

    closeInspector() {
      this.selectedGroup = null;
      this.selectedEvent = null;
      if (this.inspectorEl) this.inspectorEl.style.display = 'none';
      this.needsRedraw = true;
      this.needsMarkers = true;
    }

    _renderInspector() {
      const el = this.inspectorEl;
      if (!el) return;
      const ev = this.selectedEvent;
      if (!ev) {
        el.style.display = 'none';
        return;
      }
      const isCur = this._isCurrentEvent(ev);
      const recIdx = ev.recommended_idx || 0;
      const recSeg = ev.segments[recIdx] || ev.segments[0];

      const thumbHtml = ev.has_thumb
        ? `<img class="mpi_thumb" src="/api/thumb?path=${encodeURIComponent(ev.thumb_path)}" alt="preview">`
        : `<div class="mpi_thumb mpi_thumb_ph">🎥 暂无缩略图</div>`;

      const optsHtml = (ev.segments || []).map((s, si) => {
        const tag = s.cached ? ` [⭐${s.cached.label}]` : (si === recIdx ? ' [★触发段]' : '');
        return `<option value="${si}"${si === recIdx ? ' selected' : ''}>第${si + 1}/${ev.segment_count}段 · ${escHtml(s.stem)} (${s.size_mb}MB)${escHtml(tag)}</option>`;
      }).join('');

      let stackHtml = '';
      if (this.selectedGroup && this.selectedGroup.length > 1) {
        const itemsHtml = this.selectedGroup.map((ge, gi) => {
          const act = ge.event_id === ev.event_id ? ' on' : '';
          const icon = ge.has_cached ? '🌟' : (ge.category === 'sentry' ? '🛡️' : '📌');
          return `<div class="mpi_stack_item${act}" data-gi="${gi}">` +
            `<span class="mpi_st_l">${icon} ${escHtml(ge.title)}</span>` +
            `<span class="mpi_st_r">${escHtml(String(ge.timestamp || '').slice(5, 16))}</span>` +
            `</div>`;
        }).join('');
        stackHtml =
          `<div class="mpi_stack_box">` +
            `<div class="mpi_stack_hdr">📍 此位置共有 <b>${this.selectedGroup.length}</b> 组行车记录（点击切换）</div>` +
            `<div class="mpi_stack_list">${itemsHtml}</div>` +
          `</div>`;
      }

      const showCache = recSeg && recSeg.cached;
      const startVal = (document.getElementById('sel_start_sec') || {}).value || '6';
      const durVal = (document.getElementById('sel_dur_sec') || {}).value || '16';

      el.innerHTML =
        `<div class="mpi_hdr">` +
          `<div style="min-width:0">` +
            `<div class="mpi_title">${escHtml(ev.title)}${isCur ? ' <span class="bdg_cur">当前播放</span>' : ''}</div>` +
            `<div class="mpi_coords">📍 ${ev.lat.toFixed(4)}°N, ${ev.lon.toFixed(4)}°E · GCJ-02</div>` +
          `</div>` +
          `<button class="mpi_close" id="mpi_close_btn" title="关闭详情">✕</button>` +
        `</div>` +
        `<div class="mpi_body">` +
          `<div class="mpi_thumb_wrap">${thumbHtml}` +
            `<span class="mpi_reason_tag">${escHtml(ev.reason)}</span>` +
          `</div>` +
          `<div class="mpi_meta_row"><span>🕒 ${escHtml(ev.timestamp)}</span><span>📁 ${ev.segment_count} 段四路视频</span></div>` +
          `<div class="mpi_sec_lbl">选择 1 分钟四路片段:</div>` +
          `<select id="mpi_seg_sel" class="cd_sel" style="width:100%">${optsHtml}</select>` +
          `<div class="mpi_win_row">` +
            `<span>3D起始:</span>` +
            `<select id="mpi_start_sec" class="cd_sel">` +
              `<option value="0"${startVal === '0' ? ' selected' : ''}>0s</option>` +
              `<option value="6"${startVal === '6' ? ' selected' : ''}>6s (推荐)</option>` +
              `<option value="15"${startVal === '15' ? ' selected' : ''}>15s</option>` +
              `<option value="25"${startVal === '25' ? ' selected' : ''}>25s</option>` +
              `<option value="35"${startVal === '35' ? ' selected' : ''}>35s</option>` +
            `</select>` +
            `<span>时长:</span>` +
            `<select id="mpi_dur_sec" class="cd_sel">` +
              `<option value="12"${durVal === '12' ? ' selected' : ''}>12s</option>` +
              `<option value="16"${durVal === '16' ? ' selected' : ''}>16s (推荐)</option>` +
              `<option value="20"${durVal === '20' ? ' selected' : ''}>20s</option>` +
            `</select>` +
          `</div>` +
          `<div class="mpi_actions">` +
            `<button id="mpi_btn_cache" class="btn_cache_go" style="grid-column:1 / -1;display:${showCache ? 'block' : 'none'}">▶ 秒开 ${showCache ? escHtml(recSeg.cached.label) : ''}</button>` +
            `<button id="mpi_btn_nsr" class="btn_nsr_go">🌟 神经烘焙 3D</button>` +
            `<button id="mpi_btn_3d" class="btn_3d_go">🌐 3D世界 + AI</button>` +
            `<button id="mpi_btn_raw" class="btn_fast_go" style="grid-column:1 / -1">⚡ 四路原片 + 36Hz 遥测极速直放</button>` +
          `</div>` +
          stackHtml +
        `</div>`;

      el.style.display = 'flex';

      const segSel = document.getElementById('mpi_seg_sel');
      const cacheBtn = document.getElementById('mpi_btn_cache');
      const syncCacheBtn = () => {
        const s = ev.segments[parseInt(segSel.value, 10) || 0];
        if (s && s.cached) {
          cacheBtn.style.display = 'block';
          cacheBtn.textContent = '▶ 秒开 ' + s.cached.label;
        } else {
          cacheBtn.style.display = 'none';
        }
      };
      segSel.onchange = syncCacheBtn;

      document.getElementById('mpi_close_btn').onclick = () => this.closeInspector();
      cacheBtn.onclick = () => {
        const s = ev.segments[parseInt(segSel.value, 10) || 0];
        if (s && s.cached) this.onOpenCached(s.cached);
      };
      const launchMode = (mode) => {
        const s = ev.segments[parseInt(segSel.value, 10) || 0];
        if (!s) return;
        const st = mode === 'fast_raw' ? 0.0 : parseFloat(document.getElementById('mpi_start_sec').value || '6');
        const du = mode === 'fast_raw' ? 58.0 : parseFloat(document.getElementById('mpi_dur_sec').value || '16');
        this.onLaunchSegment(ev, s, mode, st, du);
      };
      document.getElementById('mpi_btn_nsr').onclick = () => launchMode('full_3d_nsr');
      document.getElementById('mpi_btn_3d').onclick = () => launchMode('full_3d_ai');
      document.getElementById('mpi_btn_raw').onclick = () => launchMode('fast_raw');

      el.querySelectorAll('.mpi_stack_item').forEach(node => {
        node.onclick = () => {
          const gi = parseInt(node.getAttribute('data-gi'), 10);
          if (this.selectedGroup && this.selectedGroup[gi]) {
            this.selectedEvent = this.selectedGroup[gi];
            this._renderInspector();
            this.needsRedraw = true;
            this.needsMarkers = true;
          }
        };
      });
    }

    _loop() {
      this.rafId = requestAnimationFrame(() => this._loop());
      if (!this.isVisible) return;

      const now = performance.now();
      if (this.anim) {
        const t = clamp((now - this.anim.t0) / this.anim.dur, 0, 1);
        const e = 1 - Math.pow(1 - t, 3); // cubic ease-out
        this.centerLat = this.anim.lat0 + (this.anim.lat1 - this.anim.lat0) * e;
        this.centerLon = this.anim.lon0 + (this.anim.lon1 - this.anim.lon0) * e;
        this.zoom = this.anim.z0 + (this.anim.z1 - this.anim.z0) * e;
        this.needsRedraw = true;
        this.needsMarkers = true;
        if (t >= 1) this.anim = null;
      }

      // Continuous subtle radar pulse animation when current/selected pin is visible
      const hasPulse = this.filteredEvents.some(e =>
        this._isCurrentEvent(e) || (this.selectedEvent && this.selectedEvent.event_id === e.event_id)
      );
      if (this.needsRedraw || hasPulse) {
        this._renderCanvas(now);
        this.needsRedraw = false;
      }
      if (this.needsMarkers) {
        this._rebuildMarkers();
        this.needsMarkers = false;
      }
    }
  }

  global.TeslaCamMapPicker = TeslaCamMapPicker;
})(window);
