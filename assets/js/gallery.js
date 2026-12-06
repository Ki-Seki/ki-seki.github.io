// The gallery page (layouts/gallery/list.html): a pile of photo prints, the
// newest on top until it is shuffled, and a viewer with zoom, EXIF details and
// the video of a live photo. An HDR photo needs nothing here: its file carries
// a gain map, and a browser that knows them shows it brighter by itself. Photos, thumbnails and
// their manifest (photos.json) come from the data site named by the page's
// data-src, which the gallery-data repo builds and deploys.
;(() => {
  'use strict'

  const root = document.querySelector('.gallery')
  if (!root) return

  const DEPTH = 9 // prints actually rendered in the pile
  const base = root.dataset.src.replace(/\/*$/, '/')
  const $ = (s, el = root) => el.querySelector(s)
  const $$ = (s, el = root) => [...el.querySelectorAll(s)]
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
  const mod = (a, n) => ((a % n) + n) % n
  const pad = (n) => String(n).padStart(4, '0')
  const href = (p, v) => base + p.split('/').map(encodeURIComponent).join('/') + '?v=' + v
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const finePointer = matchMedia('(hover: hover) and (pointer: fine)')
  const ms = (n) => (reduced.matches ? 1 : n)

  const table = $('.gallery-table')
  const pile = $('.gallery-pile')
  const viewer = $('.gallery-viewer')
  const frame = $('.gallery-frame', viewer)
  const lo = $('.gallery-lo', viewer)
  const hi = $('.gallery-hi', viewer)
  const cursor = $('.gallery-cursor', viewer)
  const coat = $('.gallery-finish', viewer) // the print's finish, worn by the photo near the pile
  const live = $('.gallery-live', viewer) // a live photo's video, over the photo
  const liveCtl = $('[data-live]', viewer)
  // the page under the open viewer, kept out of reach of Tab, touches and screen readers
  const behind = [document.querySelector('.header'), table, $('.gallery-bar')].filter(Boolean)

  let photos = []
  let deck = [] // indices into photos, in the order the pile is in
  let pos = 0 // absolute position of the top print; deck wraps around
  let busy = false
  let viewing = false
  let box = { bw: 0, bh: 0, b: 10, bb: 24 }
  const cards = new Map() // absolute position -> card
  const salt = Math.random().toString(36).slice(2)

  // --- randomness -----------------------------------------------------------

  function seeded(str) {
    let h = 1779033703 ^ str.length
    for (let i = 0; i < str.length; i++) {
      h = Math.imul(h ^ str.charCodeAt(i), 3432918353)
      h = (h << 13) | (h >>> 19)
    }
    return () => {
      h = Math.imul(h ^ (h >>> 16), 2246822507)
      h = Math.imul(h ^ (h >>> 13), 3266489909)
      return ((h ^= h >>> 16) >>> 0) / 4294967296
    }
  }

  function shuffled(n) {
    const a = Array.from({ length: n }, (_, i) => i)
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[a[i], a[j]] = [a[j], a[i]]
    }
    return a
  }

  // --- geometry -------------------------------------------------------------

  const photoAt = (k) => photos[deck[mod(k, deck.length)]]
  const T = (t) => `translate3d(${t.x}px, ${t.y}px, 0) rotate(${t.r}deg) scale(${t.s})`

  function measure() {
    const r = table.getBoundingClientRect()
    const bw = Math.min(r.width * (r.width < 640 ? 0.76 : 0.84), 680)
    const bh = Math.min(r.height * 0.82, 660)
    const b = Math.round(clamp(Math.min(bw, bh) * 0.022, 7, 14))
    box = { bw, bh, b, bb: Math.round(b * 2.5) }
  }

  function sizeOf(p) {
    const { bw, bh, b, bb } = box
    const s = Math.min((bw - 2 * b) / p.w, (bh - b - bb) / p.h)
    return { w: Math.round(p.w * s) + 2 * b, h: Math.round(p.h * s) + b + bb }
  }

  function restOf(p) {
    const rnd = seeded(p.id + salt)
    return {
      x: (rnd() - 0.5) * box.bw * 0.14,
      y: (rnd() - 0.5) * box.bh * 0.08,
      r: (rnd() - 0.5) * 18,
      s: 1,
    }
  }

  function stampOf(p) {
    return p.taken ? p.taken.slice(0, 10).replaceAll('-', '.') : ''
  }

  // --- pile -----------------------------------------------------------------

  function makeCard(k) {
    const p = photoAt(k)
    const { w, h } = sizeOf(p)
    const el = document.createElement('div')
    el.className = 'gallery-print'
    el.style.cssText =
      `width:${w}px;height:${h}px;margin:${-h / 2}px 0 0 ${-w / 2}px;` +
      `z-index:${1e7 - k};--b:${box.b}px;--bb:${box.bb}px;--c:${p.color}`
    el.innerHTML =
      '<div class="gallery-paper"><div class="gallery-emulsion"><img alt="" draggable="false" decoding="async"></div>' +
      `<span class="gallery-stamp">${stampOf(p)}</span></div>`
    const img = $('img', el)
    img.onload = () => img.classList.add('is-in')
    img.src = href(p.thumb, p.v)
    const card = { k, el, p, rest: restOf(p), cur: null }
    el.style.transform = T(card.rest)
    return card
  }

  function sync(enter) {
    const depth = Math.min(DEPTH, deck.length)
    for (const [k, c] of cards) {
      if (k < pos || k >= pos + depth) {
        cards.delete(k)
        c.el.animate([{ opacity: 1 }, { opacity: 0 }], ms(180)).onfinish = () => c.el.remove()
      }
    }
    for (let k = pos + depth - 1; k >= pos; k--) {
      if (cards.has(k)) continue
      const c = makeCard(k)
      cards.set(k, c)
      pile.append(c.el)
      enter?.(c, k - pos, depth)
    }
    for (const [k, c] of cards) c.el.classList.toggle('is-top', k === pos)
    updateIndex()
  }

  function updateIndex() {
    const n = deck.length
    $$('[data-cur]').forEach((el) => (el.textContent = pad(n ? mod(pos, n) + 1 : 0)))
    $$('[data-total]').forEach((el) => (el.textContent = pad(n)))
  }

  function rebuild(enter) {
    for (const c of cards.values()) c.el.remove()
    cards.clear()
    measure()
    sync(enter)
  }

  const fadeIn = (c) => c.el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: ms(320), easing: 'ease-out' })

  function deal(c, depthIndex, depth) {
    const rnd = Math.random
    const from = {
      x: c.rest.x + (rnd() - 0.5) * 80,
      y: c.rest.y - 30 - rnd() * 50,
      r: c.rest.r + (rnd() - 0.5) * 24,
      s: 1.16,
    }
    c.el.animate(
      [
        { transform: T(from), opacity: 0 },
        { transform: T(c.rest), opacity: 1 },
      ],
      {
        duration: ms(640),
        delay: ms((depth - 1 - depthIndex) * 85),
        easing: 'cubic-bezier(.2,.75,.3,1)',
        fill: 'backwards',
      }
    )
  }

  function flyIn(c, depthIndex) {
    if (depthIndex !== 0) return fadeIn(c)
    const dist = Math.max(innerWidth, innerHeight)
    const from = { x: c.rest.x - dist, y: c.rest.y + (Math.random() - 0.5) * 200, r: c.rest.r - 28, s: 1.03 }
    c.el.classList.add('is-lifted')
    c.el.animate([{ transform: T(from) }, { transform: T(c.rest) }], {
      duration: ms(560),
      easing: 'cubic-bezier(.2,.8,.25,1)',
    }).onfinish = () => c.el.classList.remove('is-lifted')
  }

  function toss(c, dx, dy, speed = 0) {
    cards.delete(c.k)
    c.el.classList.remove('is-top')
    c.el.classList.add('is-lifted')
    const len = Math.hypot(dx, dy) || 1
    const ux = dx / len
    const uy = dy / len
    const dist = Math.max(innerWidth, innerHeight) * 1.15
    const from = c.cur || c.rest
    const to = {
      x: from.x + ux * dist,
      y: from.y + uy * dist,
      r: from.r + ux * 28 + (Math.random() - 0.5) * 16,
      s: 1.03,
    }
    c.el.animate([{ transform: T(from) }, { transform: T(to) }], {
      duration: ms(clamp(640 - speed * 160, 300, 640)),
      easing: 'cubic-bezier(.25,.55,.35,1)',
      fill: 'forwards',
    }).onfinish = () => c.el.remove()
  }

  function next(dx = 1, dy = (Math.random() - 0.65) * 0.7, speed = 0) {
    const c = cards.get(pos)
    if (!c || busy) return
    dismiss()
    toss(c, dx, dy, speed)
    pos++
    sync(fadeIn)
  }

  function prev() {
    if (!deck.length || busy) return
    dismiss()
    pos--
    sync(flyIn)
  }

  function shuffle() {
    if (!deck.length || busy) return
    dismiss()
    busy = true
    let i = 0
    const leaving = [...cards.values()].sort((a, b) => a.k - b.k)
    cards.clear()
    for (const c of leaving) {
      const a = Math.random() * Math.PI * 2
      setTimeout(() => toss(c, Math.cos(a), Math.sin(a), 1), ms(i++ * 30))
    }
    setTimeout(() => {
      deck = shuffled(photos.length)
      pos = 0
      busy = false
      rebuild(deal) // from an empty table, measured now: the window may have been resized meanwhile
    }, ms(380 + leaving.length * 30))
  }

  // --- dragging the top print -------------------------------------------------

  pile.addEventListener('pointerdown', (e) => {
    const c = cards.get(pos)
    if (!c || c.el !== e.target.closest('.gallery-print') || busy || e.button > 0) return
    e.preventDefault()
    dismiss()
    const el = c.el
    el.setPointerCapture(e.pointerId)
    for (const a of el.getAnimations()) a.finish()

    const rect = el.getBoundingClientRect()
    const lever = clamp((rect.top + rect.height / 2 - e.clientY) / (rect.height / 2), -1, 1)
    const t0 = performance.now()
    const x0 = e.clientX
    const y0 = e.clientY
    let samples = [{ x: x0, y: y0, t: t0 }]
    let moved = false

    const move = (ev) => {
      const dx = ev.clientX - x0
      const dy = ev.clientY - y0
      if (!moved && Math.hypot(dx, dy) > 5) {
        moved = true
        el.classList.add('is-lifted')
      }
      if (!moved) return
      c.cur = {
        x: c.rest.x + dx,
        y: c.rest.y + dy,
        r: c.rest.r + clamp(dx * 0.05 * lever, -22, 22),
        s: 1.035,
      }
      el.style.transform = T(c.cur)
      const now = performance.now()
      samples.push({ x: ev.clientX, y: ev.clientY, t: now })
      samples = samples.filter((s) => now - s.t < 90)
    }

    const up = (ev) => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      if (!moved) {
        if (ev.type === 'pointerup' && performance.now() - t0 < 500) open()
        return
      }
      const dx = ev.clientX - x0
      const dy = ev.clientY - y0
      const first = samples[0]
      const last = samples[samples.length - 1]
      const dt = Math.max(1, last.t - first.t)
      const vx = (last.x - first.x) / dt
      const vy = (last.y - first.y) / dt
      const speed = Math.hypot(vx, vy)
      const far = Math.hypot(dx, dy) > Math.min(170, box.bw * 0.3)

      if (ev.type === 'pointerup' && (far || speed > 0.55)) {
        speed > 0.55 ? toss(c, vx, vy, speed) : toss(c, dx, dy, speed)
        pos++
        sync(fadeIn)
      } else {
        const from = c.cur
        c.cur = null
        el.style.transform = T(c.rest)
        el.animate([{ transform: T(from) }, { transform: T(c.rest) }], {
          duration: ms(460),
          easing: 'cubic-bezier(.3,1.35,.5,1)',
        })
        el.classList.remove('is-lifted')
      }
    }

    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
  })

  // --- viewer ---------------------------------------------------------------

  const stage = $('.gallery-stage', viewer)
  const info = $('.gallery-info', viewer)
  const zoomLabel = $('[data-zoom]', viewer)
  const MAX_ZOOM = 4
  const DOUBLE_TAP = 280 // ms in which a second tap makes it a double tap
  let zoom = { z: 1, x: 0, y: 0 }
  let rim = 12 // the frame's paper border, set by layout()
  let flight = 0 // counts the photo's flights, so a timer left by an earlier one does nothing
  let opener = null // what had the focus when the viewer opened
  let showInfo = false
  try {
    showInfo = localStorage.getItem('gallery:info') === '1'
  } catch {}

  const link = (p) => '#' + encodeURIComponent(p.id)

  // index of the photo the address names, or -1
  function wanted() {
    let id = ''
    try {
      id = decodeURIComponent(location.hash.slice(1))
    } catch {}
    return id ? photos.findIndex((p) => p.id === id) : -1
  }

  function step(d) {
    pos += d
    sync()
    render()
    history.replaceState(history.state, '', link(photoAt(pos)))
  }

  function render() {
    const p = photoAt(pos)
    // An <img> keeps painting its previous picture until the new one arrives,
    // so hide both layers at once and show the photo's colour meanwhile.
    frame.style.setProperty('--c', p.color)
    for (const [img, src] of [
      [lo, href(p.thumb, p.v)],
      [hi, href(p.src, p.v)],
    ]) {
      img.classList.remove('is-in')
      img.dataset.id = p.id
      img.onload = () => img.dataset.id === p.id && img.classList.add('is-in')
      img.src = src
      if (img.complete && img.naturalWidth) img.classList.add('is-in')
    }
    hi.alt = (p.made?.ai ? 'AI-generated picture' : 'Photograph') + (p.taken ? ', ' + new Date(p.taken).toDateString() : '')
    coat.dataset.stamp = stampOf(p)
    setLive(p)
    fillInfo(p)
    layout()

    for (const d of [1, -1]) {
      const q = photoAt(pos + d)
      new Image().src = href(q.src, q.v)
    }
  }

  function layout() {
    const p = photoAt(pos)
    info.hidden = !showInfo
    $('[data-act="info"]', viewer).setAttribute('aria-pressed', showInfo)
    const cs = getComputedStyle(stage)
    const sw = stage.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)
    const sh = stage.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom)
    const b = Math.round(clamp(Math.min(sw, sh) * 0.018, 7, 16))
    const s = Math.min((sw - 2 * b) / p.w, (sh - 2 * b) / p.h, 1)
    rim = b
    frame.style.setProperty('--b', b + 'px')
    frame.style.width = Math.round(p.w * s) + 2 * b + 'px'
    frame.style.height = Math.round(p.h * s) + 2 * b + 'px'
    setZoom({ z: 1, x: 0, y: 0 })
  }

  // --- a live photo's video: `live` plays it over the photo, once, with its sound

  function setLive(p) {
    stopLive()
    liveCtl.hidden = true
    live.dataset.id = p.id
    if (!p.live) {
      if (live.hasAttribute('src')) {
        live.removeAttribute('src')
        live.load() // lets go of the video it had
      }
      return
    }
    // The control appears once the browser has found a picture in the video it can show. Not all
    // can: the video is HEVC, and a browser without it reads the file, plays its sound and shows nothing.
    live.onloadedmetadata = () => live.dataset.id === p.id && live.videoWidth > 0 && (liveCtl.hidden = false)
    live.src = href(p.live.src, p.v)
  }

  // the video turned out not to play after all: the control goes, the photo stays
  function dropLive() {
    stopLive()
    liveCtl.hidden = true
  }

  function stopLive() {
    live.classList.remove('is-on')
    $('[data-act="live"]', viewer).setAttribute('aria-pressed', false)
    if (!live.paused) live.pause()
  }

  function toggleLive() {
    if (liveCtl.hidden) return
    if (!live.paused) return stopLive()
    const id = live.dataset.id
    live.currentTime = 0
    live.play().then(
      () => {
        if (live.dataset.id !== id || live.paused) return
        live.classList.add('is-on')
        $('[data-act="live"]', viewer).setAttribute('aria-pressed', true)
      },
      // stopped before it began (the viewer moved on) is no failure; a video the browser cannot play is
      (e) => e.name === 'NotSupportedError' && live.dataset.id === id && dropLive()
    )
  }

  live.addEventListener('ended', stopLive)
  live.addEventListener('error', () => live.hasAttribute('src') && dropLive())

  // --- info panel

  const fmt = (n) => String(+n.toFixed(1))

  function shutter(t) {
    return t >= 0.3 ? fmt(t) + ' s' : '1/' + Math.round(1 / t) + ' s'
  }

  // 2026-08-13T18:51:52 and +08:00 as "13 August 2026, 18:51 (UTC+8)": the time on the camera's
  // clock, in the zone it was set to
  function when(taken, tz) {
    const day = new Date(taken).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
    const zone = tz && 'UTC' + (tz === '+00:00' ? '' : tz[0] + +tz.slice(1, 3) + (tz.slice(4) === '00' ? '' : tz.slice(3)))
    return day + ', ' + taken.slice(11, 16) + (zone ? ` (${zone})` : '')
  }

  const weight = (bytes) => (bytes >= 1e6 ? fmt(bytes / 1e6) + ' MB' : Math.round(bytes / 1024) + ' KB')

  const PROGRAMS = {
    manual: 'Manual',
    program: 'Program auto',
    aperture: 'Aperture priority',
    shutter: 'Shutter priority',
    creative: 'Creative program',
    action: 'Action program',
    portrait: 'Portrait mode',
    landscape: 'Landscape mode',
  }

  function fillInfo(p) {
    const e = p.exif || {}
    const made = p.made || {}
    const rows = []
    if (p.taken) rows.push([made.ai ? 'Generated' : 'Taken', when(p.taken, p.tz)])
    if (made.tools) {
      // what wrote the file, in order, as its Content Credentials tell it
      rows.push([
        'Made with',
        made.tools.join(' → ') +
          (made.edits ? ` (${made.edits.join(', ')})` : '') +
          (made.ai ? ' · AI-generated' : ''),
      ])
    }
    const serial = (n) => (n ? ' · serial ' + n : '')
    if (e.camera) rows.push(['Camera', e.camera + (e.front ? ' · front camera' : '') + serial(e.serial)])
    if (e.lens) rows.push(['Lens', e.lens + serial(e.lens_serial)])
    const exposure = [
      e.focal && fmt(e.focal) + ' mm' + (e.focal35 && e.focal35 !== Math.round(e.focal) ? ` (${e.focal35} mm eq.)` : ''),
      e.zoom && fmt(e.zoom) + '× zoom',
      e.fnumber && 'ƒ/' + fmt(e.fnumber),
      e.exposure && shutter(e.exposure),
      e.iso && 'ISO ' + e.iso,
      e.bias && (e.bias > 0 ? '+' : '') + fmt(e.bias) + ' EV',
    ].filter(Boolean)
    if (exposure.length) rows.push(['Exposure', exposure.join(' · ')])
    const settings = [
      PROGRAMS[e.program],
      e.metering && e.metering + (e.metering === 'center' ? '-weighted' : '') + ' metering',
      e.wb && e.wb + ' white balance',
      e.flash != null && (e.flash ? 'flash fired' : 'no flash'),
    ].filter(Boolean)
    if (settings.length) rows.push(['Settings', settings.join(' · ')])
    const mode = [e.hdr && 'HDR', e.live && 'live photo', e.style && e.style + ' style'].filter(Boolean)
    if (mode.length) rows.push(['Mode', mode.join(' · ')])
    if (p.live) {
      const clip = document.createElement('a')
      clip.href = href(p.live.src, p.v)
      clip.target = '_blank'
      clip.textContent = p.live.src.split('/').pop()
      const about = [p.live.secs && fmt(p.live.secs) + ' s', p.live.bytes && weight(p.live.bytes)].filter(Boolean)
      rows.push(['Video', [clip, about.map((s) => ' · ' + s).join('')]])
    }
    if (e.gps) {
      const [lat, lon] = e.gps
      const a = document.createElement('a')
      a.href = `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=16/${lat}/${lon}`
      a.target = '_blank'
      a.rel = 'noopener noreferrer'
      a.textContent =
        `${Math.abs(lat).toFixed(4)}° ${lat < 0 ? 'S' : 'N'}, ` + `${Math.abs(lon).toFixed(4)}° ${lon < 0 ? 'W' : 'E'} ↗`
      rows.push(['Location', e.alt != null ? [a, ` · ${e.alt} m`] : a])
    }
    if (e.software) rows.push(['Software', e.software])
    if (made.author || made.copyright) {
      rows.push(['Credit', [made.author, made.copyright && '© ' + made.copyright].filter(Boolean).join(' · ')])
    }
    // the credentials themselves could not come along: re-encoding a file voids its signature
    if (made.signer) rows.push(['Credentials', 'Original signed by ' + made.signer])
    const o = p.orig
    if (o) {
      const original = [
        o.w && `${o.w} × ${o.h}`,
        o.w && fmt((o.w * o.h) / 1e6) + ' MP',
        o.format,
        o.bytes && weight(o.bytes),
      ].filter(Boolean)
      rows.push(['Original', original.join(' · ')])
    }
    const file = document.createElement('a')
    file.href = href(p.src, p.v)
    file.target = '_blank'
    file.textContent = p.src.split('/').pop()
    rows.push(['File', file])
    rows.push(['Size', [`${p.w} × ${p.h}`, p.bytes && weight(p.bytes), p.profile].filter(Boolean).join(' · ')])

    const dl = $('dl', info)
    dl.replaceChildren(
      ...rows.flatMap(([k, v]) => {
        const dt = document.createElement('dt')
        const dd = document.createElement('dd')
        dt.textContent = k
        dd.append(...[v].flat())
        return [dt, dd]
      })
    )
  }

  function toggleInfo() {
    showInfo = !showInfo
    try {
      localStorage.setItem('gallery:info', showInfo ? '1' : '0')
    } catch {}
    layout()
  }

  // --- zoom: frame keeps its fitted size; CSS translate + scale do the rest

  function origin() {
    const r = stage.getBoundingClientRect()
    return {
      r,
      x: r.left + frame.offsetLeft + frame.offsetWidth / 2,
      y: r.top + frame.offsetTop + frame.offsetHeight / 2,
    }
  }

  function setZoom(next, animate = false) {
    const { r, x: cx, y: cy } = origin()
    const z = clamp(next.z, 1, MAX_ZOOM)
    const w = frame.offsetWidth * z
    const h = frame.offsetHeight * z
    // keep the photo covering the stage once it's bigger than it
    const pan = (size, lo, hi, c, v) => (size <= hi - lo ? 0 : clamp(v, hi - c - size / 2, lo - c + size / 2))
    zoom = { z, x: pan(w, r.left, r.right, cx, next.x), y: pan(h, r.top, r.bottom, cy, next.y) }
    frame.classList.toggle('is-easing', animate && !reduced.matches)
    frame.style.translate = `${zoom.x}px ${zoom.y}px`
    frame.style.scale = zoom.z
    viewer.classList.toggle('is-zoomed', zoom.z > 1.001)
    zoomLabel.textContent = Math.round(zoom.z * 100) + '%'
  }

  // zoom to z, keeping the point under (px, py) where it is
  function zoomAt(z, px, py, animate) {
    const c = origin()
    z = clamp(z, 1, MAX_ZOOM)
    const ux = (px - c.x - zoom.x) / zoom.z
    const uy = (py - c.y - zoom.y) / zoom.z
    setZoom({ z, x: px - c.x - ux * z, y: py - c.y - uy * z }, animate)
  }

  function zoomBy(f) {
    const { r } = origin()
    zoomAt(zoom.z * f, r.left + r.width / 2, r.top + r.height / 2, true)
  }

  const resetZoom = () => setZoom({ z: 1, x: 0, y: 0 }, true)

  // --- the photo in the viewer is the pile's top print, picked up: it rises
  // from the pile when the viewer opens and goes back onto it when it closes

  const upright = { x: 0, y: 0, k: 1, r: 0, f: 0 }

  // where the frame lies on the top print: its centre's offset, scale and tilt,
  // and the print's finish (grain, sheen, vignette) at full strength
  function perch() {
    const c = cards.get(pos)
    if (!c) return upright
    const t = table.getBoundingClientRect()
    const o = origin()
    const { b, bb } = box
    const a = (c.rest.r * Math.PI) / 180
    const rise = (bb - b) / 2 // the photo sits above the print's centre: the bottom border is wider
    return {
      x: t.left + t.width / 2 + c.rest.x + Math.sin(a) * rise - o.x,
      y: t.top + t.height / 2 + c.rest.y - Math.cos(a) * rise - o.y,
      k: (c.el.offsetWidth - 2 * b) / (frame.offsetWidth - 2 * rim),
      r: c.rest.r,
      f: 1,
    }
  }

  function fly(to, eased) {
    frame.classList.toggle('is-easing', eased && !reduced.matches)
    frame.style.translate = `${to.x}px ${to.y}px`
    frame.style.scale = to.k
    frame.style.rotate = `${to.r}deg`
    finish(to.f, to.f ? to.k : 0)
  }

  // how much of the print's finish the photo wears (0 in full view, 1 on the
  // pile). It is drawn for a frame scaled by k, with the print's own borders,
  // so that on the pile it matches the print: grain, vignette, the wide bottom
  // border and the date on it.
  function finish(f, k) {
    frame.style.setProperty('--gallery-finish', f)
    if (!k) return
    frame.style.setProperty('--gallery-k', k)
    frame.style.setProperty('--gallery-pb', box.b + 'px')
    frame.style.setProperty('--gallery-pbb', box.bb + 'px')
  }

  // --- pulling the photo down: it follows the finger, turning back into the
  // print (its size, its finish) on the way, while the pile shows through

  function pull(dy, k) {
    const y = Math.max(0, dy)
    const near = Math.min(y / 320, 1)
    viewer.classList.add('is-pulling', 'is-loose')
    frame.classList.remove('is-easing')
    frame.style.translate = `0px ${y}px`
    frame.style.scale = 1 + (k - 1) * near
    finish(near, k)
    viewer.style.setProperty('--gallery-pull', Math.min(y / 360, 0.85))
  }

  function unpull() {
    const mine = ++flight
    viewer.classList.remove('is-pulling')
    viewer.style.removeProperty('--gallery-pull')
    resetZoom()
    finish(0)
    setTimeout(() => flight === mine && viewer.classList.remove('is-loose'), ms(340))
  }

  // let go far enough down, or with a flick downwards, and the viewer closes
  function drop(g, e) {
    const dy = e.clientY - g.y0
    const trail = g.trail || []
    const first = trail[0]
    const last = trail[trail.length - 1]
    const fresh = last && performance.now() - last.t < 120 && last.t > first.t
    const vy = fresh ? (last.y - first.y) / (last.t - first.t) : 0
    if (e.type === 'pointerup' && (dy > 110 || (dy > 24 && vy > 0.5))) close()
    else unpull()
  }

  // --- gestures: tap sides = prev/next, double tap = zoom, swipe, pinch, pan,
  // pull down = close

  const pointers = new Map()
  let gesture = null
  let tapTimer = 0
  let lastTap = 0
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
  const panFrom = (x, y) => ({ type: 'pan', x0: x, y0: y, start: { ...zoom }, moved: true })

  stage.addEventListener('pointerdown', (e) => {
    if (e.button > 0) return
    try {
      stage.setPointerCapture(e.pointerId)
    } catch {}
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (pointers.size === 1) {
      gesture = { type: 'pan', x0: e.clientX, y0: e.clientY, start: { ...zoom }, moved: false }
    } else if (pointers.size === 2) {
      clearTimeout(tapTimer)
      if (gesture?.pull) unpull()
      const [a, b] = [...pointers.values()]
      gesture = { type: 'pinch', d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, m0: mid(a, b), start: { ...zoom } }
    }
  })

  stage.addEventListener('pointermove', (e) => {
    moveCursor(e)
    if (!pointers.has(e.pointerId)) return
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (gesture?.type === 'pinch' && pointers.size >= 2) {
      const [a, b] = [...pointers.values()]
      const m = mid(a, b)
      const c = origin()
      const s = gesture.start
      const z = clamp((s.z * Math.hypot(a.x - b.x, a.y - b.y)) / gesture.d0, 1, MAX_ZOOM)
      const ux = (gesture.m0.x - c.x - s.x) / s.z
      const uy = (gesture.m0.y - c.y - s.y) / s.z
      setZoom({ z, x: m.x - c.x - ux * z, y: m.y - c.y - uy * z })
    } else if (gesture?.type === 'pan') {
      const dx = e.clientX - gesture.x0
      const dy = e.clientY - gesture.y0
      if (!gesture.moved && Math.hypot(dx, dy) > 6) {
        gesture.moved = true
        // at its fitted size, a drag that sets off downwards pulls the photo
        gesture.pull = zoom.z <= 1 && dy > Math.abs(dx)
      }
      if (gesture.pull) {
        gesture.k ??= perch().k
        pull(dy, gesture.k)
        const now = performance.now()
        gesture.trail = [...(gesture.trail || []), { y: e.clientY, t: now }].filter((s) => now - s.t < 90)
      } else if (zoom.z > 1 && gesture.moved) {
        viewer.classList.add('is-panning')
        setZoom({ z: zoom.z, x: gesture.start.x + dx, y: gesture.start.y + dy })
      }
    }
  })

  function release(e) {
    if (!pointers.has(e.pointerId)) return
    pointers.delete(e.pointerId)
    const g = gesture
    if (g?.type === 'pinch') {
      // the finger left on the glass keeps panning, never taps
      const rest = [...pointers.values()][0]
      gesture = rest ? panFrom(rest.x, rest.y) : null
      if (zoom.z < 1.05) resetZoom()
      return
    }
    gesture = null
    viewer.classList.remove('is-panning')
    if (g?.pull) return drop(g, e)
    if (g?.type !== 'pan' || e.type === 'pointercancel') return
    const dx = e.clientX - g.x0
    const dy = e.clientY - g.y0
    if (zoom.z <= 1 && Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(dy)) return step(dx < 0 ? 1 : -1)
    if (g.moved) return

    const now = performance.now()
    if (now - lastTap < DOUBLE_TAP) {
      clearTimeout(tapTimer)
      lastTap = 0
      return zoom.z > 1 ? resetZoom() : zoomAt(2.5, e.clientX, e.clientY, true)
    }
    lastTap = now
    if (zoom.z > 1) return
    const { r } = origin()
    const side = e.clientX < r.left + r.width / 2 ? -1 : 1
    tapTimer = setTimeout(() => step(side), DOUBLE_TAP) // wait: it may become a double tap
  }

  stage.addEventListener('pointerup', release)
  stage.addEventListener('pointercancel', release)

  stage.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault()
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY
      zoomAt(zoom.z * Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.002)), e.clientX, e.clientY)
    },
    { passive: false }
  )

  // Safari trackpad pinch (touch pinch is handled by the pointer code above)
  let gestureZ = 1
  stage.addEventListener('gesturestart', (e) => {
    if (!finePointer.matches) return
    e.preventDefault()
    gestureZ = zoom.z
  })
  stage.addEventListener('gesturechange', (e) => {
    if (!finePointer.matches) return
    e.preventDefault()
    zoomAt(gestureZ * e.scale, e.clientX, e.clientY)
  })

  function moveCursor(e) {
    if (!finePointer.matches || e.pointerType !== 'mouse' || zoom.z > 1) return cursor.classList.remove('is-on')
    const { r } = origin()
    cursor.textContent = e.clientX < r.left + r.width / 2 ? 'prev' : 'next'
    cursor.style.transform = `translate(${e.clientX + 10}px, ${e.clientY + 12}px)`
    cursor.classList.add('is-on')
  }

  stage.addEventListener('pointerleave', () => cursor.classList.remove('is-on'))

  // --- opening and closing. The open viewer is a history entry of its own,
  // so Back (on a phone, the system gesture) closes it instead of leaving the
  // page.

  // lifted: the photo rises from the pile; a photo's own link just shows it
  function show(viaKey = false, lifted = true) {
    const mine = ++flight
    opener = document.activeElement
    viewing = true
    root.classList.add('is-viewing')
    for (const el of behind) el.inert = true
    viewer.hidden = false
    viewer.style.removeProperty('--gallery-pull')
    viewer.classList.remove('is-pulling', 'is-landed')
    viewer.classList.toggle('is-loose', lifted)
    viewer.classList.toggle('can-hover', finePointer.matches)
    render()
    if (lifted) {
      fly(perch(), false)
      frame.offsetWidth // it lies on the print for one layout, and rises from there
      setTimeout(() => flight === mine && viewer.classList.remove('is-loose'), ms(340))
    }
    fly(upright, lifted)
    requestAnimationFrame(() => requestAnimationFrame(() => flight === mine && viewer.classList.add('is-open')))
    // the focus moves in: onto "close" when a key opened it, else onto the viewer itself
    ;(viaKey ? $('[data-act="close"]', viewer) : viewer).focus({ preventScroll: true })
  }

  function shut() {
    const mine = ++flight
    viewing = false
    clearTimeout(tapTimer)
    stopLive()
    viewer.classList.remove('is-open', 'is-pulling', 'is-panning')
    viewer.classList.add('is-loose')
    cursor.classList.remove('is-on')
    for (const el of behind) el.inert = false
    // the focus goes back to where it was, or at least out of the viewer
    if (opener && opener !== document.body && opener.isConnected) opener.focus({ preventScroll: true })
    else if (viewer.contains(document.activeElement)) document.activeElement.blur()
    opener = null
    fly(perch(), true)
    // the print is back on the pile just before the photo lands on it; landed,
    // the photo melts into the print, and then the viewer is done with
    setTimeout(() => flight === mine && root.classList.remove('is-viewing'), ms(220))
    setTimeout(() => flight === mine && viewer.classList.add('is-landed'), ms(340))
    setTimeout(() => flight === mine && settle(), ms(540))
  }

  // the closing viewer goes at once, wherever it has got to
  function settle() {
    flight++
    viewer.hidden = true
    viewer.classList.remove('is-landed')
    root.classList.remove('is-viewing')
  }

  // touching the pile does not wait for a closing viewer to finish
  const dismiss = () => !viewing && !viewer.hidden && settle()

  function open(viaKey = false) {
    if (!deck.length || busy) return
    history.pushState({ galleryViewer: true }, '', link(photoAt(pos)))
    show(viaKey)
  }

  // A photo's own link starts in the viewer with no entry of the pile behind
  // it; closing then only clears the address.
  function close() {
    if (!viewing) return
    shut()
    if (history.state?.galleryViewer) history.back()
    else history.replaceState(null, '', location.pathname + location.search)
  }

  // Back closed the viewer, or Forward returned to a photo
  addEventListener('popstate', () => {
    const at = wanted()
    if (at < 0) return viewing && shut()
    pos += mod(deck.indexOf(at) - pos, deck.length)
    sync()
    viewing ? render() : show()
  })

  // --- controls -------------------------------------------------------------

  const actions = {
    next: () => next(),
    prev,
    shuffle,
    close,
    info: toggleInfo,
    live: toggleLive,
    vnext: () => step(1),
    vprev: () => step(-1),
    zoomin: () => zoomBy(1.5),
    zoomout: () => zoomBy(1 / 1.5),
  }

  root.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-act]')
    if (btn) actions[btn.dataset.act]()
  })

  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return
    if ((e.key === 'Enter' || e.key === ' ') && e.target.closest('button, a')) return
    const k = e.key
    if (viewing) {
      if (k === 'Escape') close()
      else if (k === 'ArrowRight') step(1)
      else if (k === 'ArrowLeft') step(-1)
      else if (k === '+' || k === '=') zoomBy(1.5)
      else if (k === '-' || k === '_') zoomBy(1 / 1.5)
      else if (k === '0') resetZoom()
      else if (k === 'i') toggleInfo()
      else if (k === 'l') toggleLive()
      else return
      e.preventDefault()
      return
    }
    if (k === 'ArrowRight' || k === 'ArrowDown' || k === ' ') next()
    else if (k === 'ArrowLeft' || k === 'ArrowUp') prev()
    else if (k === 'Enter') open(true)
    else if (k === 's') shuffle()
    else return
    e.preventDefault()
  })

  let resizeTimer
  addEventListener('resize', () => {
    clearTimeout(resizeTimer)
    resizeTimer = setTimeout(() => {
      if (!busy) rebuild() // a shuffle deals the pile afresh when it ends
      if (viewing) layout()
    }, 120)
  })

  // --- boot -----------------------------------------------------------------

  fetch(base + 'photos.json', { cache: 'no-cache' })
    .then((r) => (r.ok ? r.json() : []))
    .catch(() => [])
    .then((list) => {
      photos = list
      if (!photos.length) {
        $('.gallery-empty').hidden = false
        updateIndex()
        return
      }
      // The manifest lists the photos newest first, by the moment each was taken: the data site
      // has already set the cameras' clocks against their time zones. The pile starts in that order.
      deck = photos.map((_, i) => i)
      const at = wanted()
      if (at >= 0) pos = deck.indexOf(at) // the pile opens at the photo the address names
      measure()
      if (at >= 0) {
        sync()
        show(false, false)
      } else {
        sync(deal)
      }
    })
})()
