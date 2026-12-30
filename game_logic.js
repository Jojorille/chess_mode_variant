let game_room = sessionStorage.getItem('chess_room_id') || null;
let player_color = sessionStorage.getItem('chess_player_color') || null;

const urlParams = new URLSearchParams(window.location.search);
if (urlParams.has('join')) {
    const joinId = urlParams.get('join');
    const savedRoom = sessionStorage.getItem('chess_room_id');
    const savedColor = sessionStorage.getItem('chess_player_color');
    game_room = joinId;
    if (savedRoom === joinId && (savedColor === 'white' || savedColor === 'black')) {
        player_color = savedColor;
    } else {
        player_color = 'guest';
        sessionStorage.removeItem('chess_player_color');
    }
    sessionStorage.setItem('chess_room_id', game_room);
}

const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const host = window.location.host || "localhost:8000";

const WS_URL = `${wsProtocol}//${host}/ws`;
const API_URL = `${protocol}//${host}`;

let ws;
let current_state = null;
let selected_pos = null; 

const PIECE_SVG_SHAPES = {
    p: `<path class="piece-body" d="M22.5,9 C19.5,9 17.5,11.3 17.5,14 C17.5,15.9 18.6,17.6 20.2,18.4 C17.3,20 15.5,22.9 15.5,26.3 C15.5,28.8 16.6,31 18.3,32.5 L12.5,36.5 L12.5,39.5 L32.5,39.5 L32.5,36.5 L26.7,32.5 C28.4,31 29.5,28.8 29.5,26.3 C29.5,22.9 27.7,20 24.8,18.4 C26.4,17.6 27.5,15.9 27.5,14 C27.5,11.3 25.5,9 22.5,9 Z"/>
        <path class="piece-detail" d="M14.5,36.5 L30.5,36.5 M18.5,32.5 L26.5,32.5"/>`,
    r: `<path class="piece-body" d="M11,39.5 L34,39.5 L34,36 L11,36 Z M13,36 L15,32 L30,32 L32,36 Z M15,32 L15,18 L12,15 L12,9 L17,9 L17,12.5 L20,12.5 L20,9 L25,9 L25,12.5 L28,12.5 L28,9 L33,9 L33,15 L30,18 L30,32 Z"/>
        <path class="piece-detail" d="M15,18 L30,18 M15,32 L30,32"/>`,
    n: `<path class="piece-body" d="M12,39.5 L33.5,39.5 L33.5,36 L12,36 Z M14,36 C14.5,30 18.5,27 20.5,24.5 C19.5,23 17,22.5 14.5,24 C13.5,24.6 12,24 11.5,22.5 C10.5,20 12.5,16.5 15.5,14 C16,12 16,9.5 17.5,8.5 C18.5,9.5 19.5,11 20,11.8 C22.5,10.8 26,11.5 29,14.5 C32.5,18 33.5,24.5 32.5,36 Z"/>
        <circle class="piece-detail-fill" cx="17.2" cy="16.2" r="1.4"/>
        <path class="piece-detail" d="M14,36 L32,36"/>`,
    b: `<path class="piece-body" d="M11,39.5 L34,39.5 L34,36.5 L28.5,34 C30.5,31.5 31.5,28 31,24 C30.5,19.5 27.5,15.8 24.5,14 C25.3,13.2 25.8,12.1 25.8,10.8 C25.8,9 24.3,7.5 22.5,7.5 C20.7,7.5 19.2,9 19.2,10.8 C19.2,12.1 19.7,13.2 20.5,14 C17.5,15.8 14.5,19.5 14,24 C13.5,28 14.5,31.5 16.5,34 L11,36.5 Z"/>
        <path class="piece-detail" d="M18.5,23.5 L26.5,23.5 M22.5,19.5 L22.5,27.5 M16.5,34 L28.5,34"/>`,
    q: `<path class="piece-body" d="M9,14 C10.4,14 11.5,15.1 11.5,16.5 C11.5,17.2 11.2,17.8 10.8,18.2 L16,25 L16.5,15.4 C15.6,15 15,14.1 15,13 C15,11.6 16.1,10.5 17.5,10.5 C18.9,10.5 20,11.6 20,13 C20,13.9 19.5,14.7 18.8,15.1 L22.5,24.5 L26.2,15.1 C25.5,14.7 25,13.9 25,13 C25,11.6 26.1,10.5 27.5,10.5 C28.9,10.5 30,11.6 30,13 C30,14.1 29.4,15 28.5,15.4 L29,25 L34.2,18.2 C33.8,17.8 33.5,17.2 33.5,16.5 C33.5,15.1 34.6,14 36,14 C37.4,14 38.5,15.1 38.5,16.5 C38.5,17.6 37.8,18.5 36.8,18.8 L32.5,34 L34,36.5 L34,39.5 L11,39.5 L11,36.5 L12.5,34 L8.2,18.8 C7.2,18.5 6.5,17.6 6.5,16.5 C6.5,15.1 7.6,14 9,14 Z"/>
        <path class="piece-detail" d="M12.5,34 L32.5,34 M11.5,36.5 L33.5,36.5"/>`,
    k: `<path class="piece-body" d="M21,6 L24,6 L24,9.5 L27.5,9.5 L27.5,12.5 L24,12.5 L24,16 C28.5,14.5 34.5,16 36,21.5 C37,25.5 34.5,30 32,33.5 L34,36.5 L34,39.5 L11,39.5 L11,36.5 L13,33.5 C10.5,30 8,25.5 9,21.5 C10.5,16 16.5,14.5 21,16 L21,12.5 L17.5,12.5 L17.5,9.5 L21,9.5 Z"/>
        <path class="piece-detail" d="M13,33.5 L32,33.5 M11.5,36.5 L33.5,36.5 M22.5,16 L22.5,33.5"/>`
};

function getPieceSvgMarkup(pieceCharOrType, explicitColor = null) {
    if (!pieceCharOrType) return '';
    const pType = pieceCharOrType.toLowerCase();
    const shape = PIECE_SVG_SHAPES[pType];
    if (!shape) return pieceCharOrType;
    const isWhite = explicitColor
        ? explicitColor === 'white'
        : pieceCharOrType === pieceCharOrType.toUpperCase();
    const colorClass = isWhite ? 'piece-svg-white' : 'piece-svg-black';
    return `<svg class="chess-piece-svg ${colorClass}" viewBox="0 0 45 45" aria-hidden="true">${shape}</svg>`;
}

const VARIANT_NAMES = {
    'classic': 'Classique', 'chess960': 'Chess 960', 'clubhouse': 'Club House',
    'fog': 'Brouillard de Guerre', 'antichess': 'Qui perd gagne',
    'hidden_queen': 'Dame Cachée', 'bataille': 'Bataille Chess',
    'clash_chess': 'Clash Chess (Temps Réel)'
};

const CLASH_SPAWN_COSTS = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const CLASH_MOVE_COSTS = { p: 1, k: 1, n: 1, b: 1, r: 2, q: 1 };
const CLASH_AZERTY_SHORTCUTS = { a: 'p', z: 'n', e: 'b', r: 'r', t: 'q' };
const CLASH_PRECHARGE_WINDOW_SEC = 0.28;
const CLASH_ENERGY_RATES = { 1: 2 / 3, 2: 4 / 3, 3: 2.0 };
const CLASH_RATE_LABELS = {
    1: '×1 (+1 / 1.50s)',
    2: '×2 (+1 / 0.75s)',
    3: '×3 (+1 / 0.50s)'
};
const CLASH_RING_CIRCUMFERENCE = 2 * Math.PI * 42;

let clashModeActive = false;
let clashSnapshot = null;
let clashSnapshotTime = 0;
let clashLastFrameTime = 0;
let clashAnimFrameId = null;
let clashBoardCells = [];
let clashPieceNodes = new Map();
let clashTargetNodes = new Map();
let clashEnergySegNodes = [];
let clashEnergyLastWhole = null;
let clashEnergySparks = [];
let clashCardWasAffordable = { p: null, n: null, b: null, r: null, q: null };
let clashHoveredSquare = null;
let clashHoverPreviewKey = '';
let selectedClashDeckPiece = null;
let selectedClashPieceId = null;
let clashDragState = null;
let seenClashEventIds = new Set();
let clashParticles = [];
let clashShockwaves = [];

// Audio, Clocks, History, Rematch & Lobby Demo state
let historyIndex = null;
let fogVisionMode = 'omniscient';
let lastAudioMoveSignature = null;
let lastAudioStatus = null;
let clockSnapshot = null;
let clockSnapshotTime = 0;
let clockTickIntervalId = null;
let demoLoopIntervalId = null;
let demoCurrentStep = 0;

const UI_ICONS = {
    home: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10.5 12 3l9 7.5"/><path d="M5 9.5V20h14V9.5"/><path d="M9.5 20v-6h5v6"/></svg>`,
    refresh: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>`,
    clipboard: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`,
    crown: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 17.5 2.5 7.5l5.2 4.2L12 5.5l4.3 6.2 5.2-4.2-1 10H3.5Z"/><path d="M4.5 20.5h15"/></svg>`,
    hourglass: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 2h12"/><path d="M6 22h12"/><path d="M7 2c0 5 5 6 5 10s-5 5-5 10"/><path d="M17 2c0 5-5 6-5 10s5 5 5 10"/></svg>`,
    soundOn: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
    soundOff: `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`
};

const SoundEngine = {
    ctx: null,
    muted: localStorage.getItem('chess_sound_muted') === '1',
    activeLaserVoices: 0,

    ensureContext() {
        if (this.muted) return null;
        if (!this.ctx) {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (AudioCtx) this.ctx = new AudioCtx();
        }
        if (this.ctx && this.ctx.state === 'suspended') {
            this.ctx.resume().catch(() => {});
        }
        return this.ctx;
    },

    toggleMute() {
        this.muted = !this.muted;
        localStorage.setItem('chess_sound_muted', this.muted ? '1' : '0');
        this.syncButtons();
    },

    syncButtons() {
        const iconMarkup = this.muted ? UI_ICONS.soundOff : UI_ICONS.soundOn;
        ['sound-toggle-header-btn', 'sound-toggle-lobby-btn', 'sound-toggle-btn'].forEach(id => {
            const btn = document.getElementById(id);
            if (btn) btn.innerHTML = iconMarkup;
        });
    },

    // --- Classic Wooden Chess.com-style sounds ---
    _playWoodThock(freqStart, freqEnd, dur, gainVal) {
        const ctx = this.ensureContext();
        if (!ctx) return;
        const t = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(freqStart, t);
        osc.frequency.exponentialRampToValueAtTime(freqEnd, t + dur);
        gain.gain.setValueAtTime(gainVal, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + dur + 0.01);
    },

    playClassicMove() {
        this._playWoodThock(175, 82, 0.065, 0.28);
    },

    playClassicCapture() {
        this._playWoodThock(260, 72, 0.09, 0.36);
    },

    playClassicCastle() {
        this._playWoodThock(175, 82, 0.06, 0.26);
        setTimeout(() => this._playWoodThock(195, 88, 0.06, 0.26), 95);
    },

    playClassicCheck() {
        const ctx = this.ensureContext();
        if (!ctx) return;
        this._playWoodThock(210, 85, 0.07, 0.25);
        const t = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(520, t);
        osc.frequency.exponentialRampToValueAtTime(680, t + 0.09);
        gain.gain.setValueAtTime(0.14, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.15);
    },

    playClassicPromote() {
        const ctx = this.ensureContext();
        if (!ctx) return;
        const notes = [440, 554.37, 659.25];
        notes.forEach((freq, idx) => {
            const t = ctx.currentTime + idx * 0.055;
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'triangle';
            osc.frequency.setValueAtTime(freq, t);
            gain.gain.setValueAtTime(0.16, t);
            gain.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(t);
            osc.stop(t + 0.15);
        });
    },

    // --- Clash Chess Galactic 8-bit Retro sounds ---
    playClashMove() {
        const ctx = this.ensureContext();
        if (!ctx) return;
        const t = ctx.currentTime;
        const osc = ctx.createOscillator();
        const filter = ctx.createBiquadFilter();
        const gain = ctx.createGain();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(210, t);
        osc.frequency.exponentialRampToValueAtTime(420, t + 0.07);
        osc.frequency.exponentialRampToValueAtTime(160, t + 0.15);
        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(950, t);
        gain.gain.setValueAtTime(0.11, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.15);
        osc.connect(filter);
        filter.connect(gain);
        gain.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.16);
    },

    playClashCapture() {
        const ctx = this.ensureContext();
        if (!ctx || this.activeLaserVoices >= 2) return;
        this.activeLaserVoices += 1;
        const t = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'square';
        osc.frequency.setValueAtTime(920, t);
        osc.frequency.exponentialRampToValueAtTime(170, t + 0.11);
        gain.gain.setValueAtTime(0.12, t);
        gain.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.onended = () => {
            this.activeLaserVoices = Math.max(0, this.activeLaserVoices - 1);
        };
        osc.start(t);
        osc.stop(t + 0.125);
    },

    playClashPromote() {
        const ctx = this.ensureContext();
        if (!ctx) return;
        const notes = [523.25, 659.25, 783.99, 1046.5];
        notes.forEach((freq, idx) => {
            const t = ctx.currentTime + idx * 0.055;
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'square';
            osc.frequency.setValueAtTime(freq, t);
            gain.gain.setValueAtTime(0.1, t);
            gain.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(t);
            osc.stop(t + 0.09);
        });
    }
};

const VARIANT_DESCRIPTIONS = {
    classic: "Échecs classiques avec roque, prise en passant et promotion.",
    chess960: "Position initiale aléatoire (960 possibilités), roque inclus.",
    fog: "Brouillard de guerre : vous ne voyez que vos cases et destinations légales.",
    antichess: "Qui perd gagne : captures obligatoires, le premier sans pièce gagne."
};

const VARIANT_DEMOS = {
    hidden_queen: [
        {
            caption: "1/3 — Choisissez secrètement un pion pour cacher votre Dame.",
            board: [['k','','','r'],['','','',''],['','','',''],['P','P','','K']],
            highlights: [[3, 0], [3, 1]],
            badge: [3, 1, 'crown']
        },
        {
            caption: "2/3 — Le pion caché avance d'une case tout droit sans se révéler.",
            board: [['k','','','r'],['','','',''],['','P','',''],['P','','','K']],
            highlights: [[2, 1]],
            badge: [2, 1, 'crown']
        },
        {
            caption: "3/3 — Coup de Dame ! La Dame Cachée traverse la diagonale et capture la Tour.",
            board: [['k','','','Q'],['','','',''],['','','',''],['P','','','K']],
            highlights: [[2, 1], [0, 3]]
        }
    ],
    clubhouse: [
        {
            caption: "1/3 — Le Fou blanc vise la Tour noire en ligne diagonale.",
            board: [['k','','',''],['','','r',''],['','','',''],['B','','','K']],
            highlights: [[3, 0], [1, 2]]
        },
        {
            caption: "2/3 — Capture : le Fou prend la Tour, qui rejoint votre réserve.",
            board: [['k','','',''],['','','B',''],['','','',''],['','','','K']],
            highlights: [[1, 2]]
        },
        {
            caption: "3/3 — Parachutage : replacez directement la Tour capturée sur le plateau !",
            board: [['k','','R',''],['','','B',''],['','','',''],['','','','K']],
            highlights: [[0, 2]]
        }
    ],
    clash_chess: [
        {
            caption: "1/3 — Temps réel ! Tour et Fou sont prêts dans votre moitié de terrain.",
            board: [['','','k',''],['','','','p'],['','','',''],['R','B','','K']],
            highlights: [[3, 0], [3, 1]]
        },
        {
            caption: "2/3 — Déplacement simultané : la Tour file en ligne droite, le Fou en diagonale !",
            board: [['R','','k',''],['','','','B'],['','','',''],['','','','K']],
            highlights: [[0, 0], [1, 3]]
        },
        {
            caption: "3/3 — La Tour glisse sur la ligne et percute le Roi adverse !",
            board: [['','','R',''],['','','','B'],['','','',''],['','','','K']],
            highlights: [[0, 0], [0, 2]]
        }
    ],
    bataille: [
        {
            caption: "1/4 — Phase secrète : la moitié adverse est masquée pendant le placement.",
            board: [['','','',''],['','','',''],['','','',''],['','','','']],
            fogRows: [0, 1],
            highlights: [[2, 0], [2, 2], [3, 1]]
        },
        {
            caption: "2/4 — Placez librement vos pièces sur votre moitié de terrain.",
            board: [['','','',''],['','','',''],['R','','B',''],['','K','','']],
            fogRows: [0, 1],
            highlights: [[2, 0], [2, 2], [3, 1]]
        },
        {
            caption: "3/4 — Les deux armées sont prêtes et se révèlent simultanément.",
            board: [['','k','','r'],['','b','',''],['R','','B',''],['','K','','']],
            highlights: [[2, 0]]
        },
        {
            caption: "4/4 — Début du match : la Tour blanche avance tout droit sur sa colonne !",
            board: [['R','k','','r'],['','b','',''],['','','B',''],['','K','','']],
            highlights: [[2, 0], [0, 0]]
        }
    ]
};

function renderDemoStep(variant) {
    const steps = VARIANT_DEMOS[variant];
    if (!steps || !steps.length) return;
    const step = steps[demoCurrentStep % steps.length];
    const boardEl = document.getElementById('variant-demo-board');
    const capEl = document.getElementById('variant-demo-caption');
    const dotsEl = document.getElementById('variant-demo-dots');
    if (!boardEl || !capEl || !dotsEl) return;

    boardEl.innerHTML = '';
    for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
            const cell = document.createElement('div');
            cell.className = 'demo-cell ' + ((r + c) % 2 === 1 ? 'demo-dark' : 'demo-light');
            if (step.fogRows && step.fogRows.includes(r)) {
                cell.classList.add('demo-fog');
            }
            if (step.highlights && step.highlights.some(([hr, hc]) => hr === r && hc === c)) {
                cell.classList.add('demo-highlight');
            }
            const piece = step.board[r][c];
            if (piece) {
                cell.innerHTML = getPieceSvgMarkup(piece);
            }
            if (step.badge && step.badge[0] === r && step.badge[1] === c) {
                const b = document.createElement('span');
                b.className = 'demo-crown-badge';
                b.innerHTML = step.badge[2] === 'crown' ? UI_ICONS.crown : step.badge[2];
                cell.appendChild(b);
            }
            boardEl.appendChild(cell);
        }
    }
    capEl.innerText = step.caption;
    dotsEl.innerHTML = '';
    steps.forEach((_, idx) => {
        const dot = document.createElement('span');
        dot.className = 'demo-dot' + (idx === (demoCurrentStep % steps.length) ? ' active' : '');
        dotsEl.appendChild(dot);
    });
}

const CLIENT_BOT_VARIANTS = ['classic', 'chess960', 'clubhouse', 'fog'];
const BOT_SUPPORTED_VARIANTS = ['classic', 'chess960', 'clubhouse', 'fog', 'bataille', 'hidden_queen', 'clash_chess'];

const BOT_AVATAR_MAP = {
    white: {
        beginner: '/profil_blanc_noir/profil_blanc_sf_pion.png',
        amateur: '/profil_blanc_noir/profil_blanc_sf_fou.png',
        im: '/profil_blanc_noir/profil_blanc_sf_roi.png',
        gm: '/profil_blanc_noir/profil_blanc_sf_dame.png',
    },
    black: {
        beginner: '/profil_blanc_noir/profil_bot_noir_sf_pion.png',
        amateur: '/profil_blanc_noir/profil_bot_noir_sf_fou.png',
        im: '/profil_blanc_noir/profil_bot_noir_sf_roi.png',
        gm: '/profil_blanc_noir/profil_bot_noir_sf_dame.png',
    },
};

const BOT_LEVEL_LABELS = {
    beginner: 'Débutant',
    amateur: 'Amateur',
    im: 'Maître International',
    gm: 'Grand Maître',
};

function getBotAvatarUrl(level, botColor) {
    const colorKey = botColor === 'white' ? 'white' : 'black';
    const levelKey = BOT_AVATAR_MAP[colorKey][level] ? level : 'amateur';
    return BOT_AVATAR_MAP[colorKey][levelKey];
}

function updateMenuBotPreview() {
    const previewImg = document.getElementById('bot-level-preview-avatar');
    const amateurImg = document.getElementById('amateur-bot-preview-avatar');
    const levelSelect = document.getElementById('bot-level-select');
    const colorSelect = document.getElementById('color-select');
    const playerChoice = colorSelect ? colorSelect.value : 'random';
    const previewBotColor = playerChoice === 'black' ? 'white' : 'black';

    if (previewImg && levelSelect) {
        const level = levelSelect.value || 'amateur';
        previewImg.src = getBotAvatarUrl(level, previewBotColor);
        previewImg.alt = BOT_LEVEL_LABELS[level] || 'Avatar du bot';
    }
    if (amateurImg) {
        amateurImg.src = getBotAvatarUrl('amateur', previewBotColor);
        amateurImg.alt = 'Avatar Bot Amateur (~1200 Elo)';
    }
}

function updateBotOpponentUI(state) {
    const row = document.getElementById('bot-opponent-row');
    const badge = document.getElementById('bot-opponent-badge');
    const avatarImg = document.getElementById('bot-opponent-avatar');
    const nameEl = document.getElementById('bot-opponent-name');
    if (!row || !badge || !avatarImg || !nameEl) return;

    if (!state || !state.is_bot_game || state.in_lobby) {
        row.classList.add('hidden');
        return;
    }

    const botColor = (state.bot_color === 'white' || state.bot_color === 'black')
        ? state.bot_color
        : (player_color === 'white' ? 'black' : 'white');
    const level = (state.is_client_bot_game || state.variant === 'hidden_queen' || state.variant === 'clash_chess')
        ? (state.bot_level || 'amateur')
        : 'amateur';
    const avatarUrl = getBotAvatarUrl(level, botColor);

    if (avatarImg.getAttribute('src') !== avatarUrl) {
        avatarImg.setAttribute('src', avatarUrl);
    }
    avatarImg.alt = BOT_LEVEL_LABELS[level] || 'Bot';
    nameEl.innerText = BOT_LEVEL_LABELS[level] || 'Bot';
    row.classList.remove('hidden');
}

const BLENDER_BOT_WIN_ANIMATIONS = {
    beginner_white: '/profil_blanc_noir/pion_blanc.webm',
    beginner_black: '/profil_blanc_noir/pion_noir.webm',
    amateur_white: '/profil_blanc_noir/fou_blanc.webm',
    amateur_black: '/profil_blanc_noir/fou_noir.webm',
    im_white: '/profil_blanc_noir/roi_blanc.webm',
    gm_white: '/profil_blanc_noir/dame_blanche.webm',
};

const BLENDER_BOT_WIN_LOOP_ANIMATIONS = {
    beginner_white: '/profil_blanc_noir/pion_blanc_loop.webm',
    beginner_black: '/profil_blanc_noir/pion_noir_loop.webm',
    amateur_white: '/profil_blanc_noir/fou_blanc_loop.webm',
    amateur_black: '/profil_blanc_noir/fou_noir_loop.webm',
};

let lastEndgameFxSignature = null;
let endgameShatterTimerId = null;
let endgameControlsTimerId = null;
let endgameRafId = null;

function resetEndgameAnimation(clearSignature = true) {
    if (endgameShatterTimerId) {
        clearTimeout(endgameShatterTimerId);
        endgameShatterTimerId = null;
    }
    if (endgameControlsTimerId) {
        clearTimeout(endgameControlsTimerId);
        endgameControlsTimerId = null;
    }
    if (endgameRafId) {
        cancelAnimationFrame(endgameRafId);
        endgameRafId = null;
    }
    if (clearSignature) {
        lastEndgameFxSignature = null;
    }

    const boardContainer = document.getElementById('board-container');
    if (boardContainer) {
        boardContainer.classList.remove('board-defeat-gray');
    }

    const overlay = document.getElementById('endgame-fx-overlay');
    if (overlay) {
        overlay.classList.add('hidden');
        overlay.classList.remove('is-victory', 'is-defeat', 'is-arrived', 'is-shattered', 'has-blender-anim');
    }

    const iconWrap = document.getElementById('endgame-fx-icon-wrap');
    if (iconWrap) {
        iconWrap.style.removeProperty('--fx-start-x');
        iconWrap.style.removeProperty('--fx-start-y');
        iconWrap.style.removeProperty('--fx-start-scale');
    }

    const avatarEl = document.getElementById('endgame-fx-avatar');
    if (avatarEl) {
        avatarEl.classList.remove('hidden', 'is-blender-webp');
    }

    const videoEl = document.getElementById('endgame-fx-video');
    if (videoEl) {
        videoEl.onerror = null;
        videoEl.onended = null;
        try {
            videoEl.pause();
            videoEl.currentTime = 0;
        } catch (err) {
            // Ignorer si la vidéo n'est pas encore prête
        }
        videoEl.classList.add('hidden');
    }

    const controls = document.getElementById('controls');
    if (controls) {
        controls.classList.remove('endgame-controls-waiting');
    }

    const colorModal = document.getElementById('rematch-color-modal');
    if (colorModal) {
        colorModal.classList.remove('endgame-modal-waiting');
    }
}

function getWinningBotQuestKey(state, outcome) {
    if (outcome !== 'defeat' || !state || !state.is_bot_game) {
        return null;
    }
    const questBotColor = (state.bot_color === 'white' || state.bot_color === 'black')
        ? state.bot_color
        : (player_color === 'white' ? 'black' : 'white');
    const questBotLevel = state.is_client_bot_game
        ? (state.bot_level || 'amateur')
        : (state.bot_level || 'amateur');
    return `${questBotLevel}_${questBotColor}`;
}

function getWinningBotBlenderAnimUrl(state, outcome) {
    const questBotKey = getWinningBotQuestKey(state, outcome);
    return questBotKey ? (BLENDER_BOT_WIN_ANIMATIONS[questBotKey] || null) : null;
}

function getWinningBotBlenderLoopUrl(state, outcome) {
    const questBotKey = getWinningBotQuestKey(state, outcome);
    return questBotKey ? (BLENDER_BOT_WIN_LOOP_ANIMATIONS[questBotKey] || null) : null;
}

function getEndgameIconUrl(state, outcome) {
    if (outcome === 'defeat') {
        if (state && state.is_bot_game) {
            const botColor = (state.bot_color === 'white' || state.bot_color === 'black')
                ? state.bot_color
                : (player_color === 'white' ? 'black' : 'white');
            const level = state.is_client_bot_game ? (state.bot_level || 'amateur') : (state.bot_level || 'amateur');
            return getBotAvatarUrl(level, botColor);
        }
        const oppColor = player_color === 'white' ? 'black' : 'white';
        return getBotAvatarUrl('im', oppColor);
    }
    const ownColor = (player_color === 'white' || player_color === 'black') ? player_color : 'white';
    return getBotAvatarUrl('im', ownColor);
}

function updateEndgameAnimation(state) {
    if (!state || state.in_lobby || state.status !== 'game_over') {
        if (lastEndgameFxSignature !== null) {
            resetEndgameAnimation();
        }
        return;
    }

    if (state.winner !== 'white' && state.winner !== 'black') {
        resetEndgameAnimation();
        return;
    }

    if (player_color !== 'white' && player_color !== 'black') {
        return;
    }

    const outcome = state.winner === player_color ? 'victory' : 'defeat';
    const winReason = state.win_reason || (state.clash && state.clash.win_reason) || '';
    const sig = `${state.variant || ''}_${state.winner}_${winReason}_${state.ply_count || 0}_${outcome}`;
    if (sig === lastEndgameFxSignature) {
        return;
    }

    resetEndgameAnimation();
    lastEndgameFxSignature = sig;

    const boardContainer = document.getElementById('board-container');
    const overlay = document.getElementById('endgame-fx-overlay');
    const titleEl = document.getElementById('endgame-fx-title');
    const titleShards = document.querySelectorAll('#endgame-title-shards .endgame-title-shard');
    const iconWrap = document.getElementById('endgame-fx-icon-wrap');
    const avatarEl = document.getElementById('endgame-fx-avatar');
    const videoEl = document.getElementById('endgame-fx-video');
    const controls = document.getElementById('controls');
    const colorModal = document.getElementById('rematch-color-modal');
    if (!boardContainer || !overlay || !titleEl || !iconWrap || !avatarEl) return;

    const questTitleText = outcome === 'victory' ? 'VICTOIRE' : 'DÉFAITE';
    titleEl.innerText = questTitleText;
    titleShards.forEach((shard) => {
        shard.textContent = questTitleText;
    });

    const iconUrl = getEndgameIconUrl(state, outcome);
    const questBlenderAnimUrl = getWinningBotBlenderAnimUrl(state, outcome);
    const questBlenderLoopUrl = getWinningBotBlenderLoopUrl(state, outcome);
    const questIsWebm = Boolean(questBlenderAnimUrl && questBlenderAnimUrl.toLowerCase().endsWith('.webm'));
    const questIsWebp = Boolean(questBlenderAnimUrl && questBlenderAnimUrl.toLowerCase().endsWith('.webp'));

    avatarEl.alt = outcome === 'victory' ? 'Victoire' : 'Défaite';

    if (questIsWebm && videoEl) {
        overlay.classList.add('has-blender-anim');
        avatarEl.setAttribute('src', iconUrl);
        avatarEl.classList.add('hidden');
        avatarEl.classList.remove('is-blender-webp');

        videoEl.onended = null;
        if (videoEl.getAttribute('src') !== questBlenderAnimUrl) {
            videoEl.setAttribute('src', questBlenderAnimUrl);
            videoEl.load();
        }
        videoEl.muted = true;
        videoEl.playsInline = true;
        videoEl.loop = !questBlenderLoopUrl;
        try {
            videoEl.currentTime = 0;
        } catch (err) {
            // Ignorer si les métadonnées vidéo ne sont pas encore chargées
        }
        if (questBlenderLoopUrl) {
            videoEl.onended = () => {
                videoEl.onended = null;
                videoEl.loop = true;
                videoEl.setAttribute('src', questBlenderLoopUrl);
                videoEl.load();
                const questLoopPromise = videoEl.play();
                if (questLoopPromise && typeof questLoopPromise.catch === 'function') {
                    questLoopPromise.catch(() => {});
                }
            };
        }
        videoEl.onerror = () => {
            videoEl.onended = null;
            videoEl.classList.add('hidden');
            overlay.classList.remove('has-blender-anim');
            avatarEl.classList.remove('hidden', 'is-blender-webp');
        };
        videoEl.classList.remove('hidden');
        const questPlayPromise = videoEl.play();
        if (questPlayPromise && typeof questPlayPromise.catch === 'function') {
            questPlayPromise.catch(() => {});
        }
    } else if (questIsWebp) {
        overlay.classList.add('has-blender-anim');
        if (videoEl) {
            videoEl.pause();
            videoEl.classList.add('hidden');
        }
        avatarEl.classList.remove('hidden');
        avatarEl.classList.add('is-blender-webp');
        avatarEl.setAttribute('src', `${questBlenderAnimUrl}?t=${Date.now()}`);
    } else {
        overlay.classList.remove('has-blender-anim');
        if (videoEl) {
            videoEl.pause();
            videoEl.classList.add('hidden');
        }
        avatarEl.classList.remove('hidden', 'is-blender-webp');
        avatarEl.setAttribute('src', iconUrl);
    }

    // Calcul du point de départ de l'icône (depuis l'avatar du bot en Solo Défaite, ou haut/bas du plateau)
    let startX = 0;
    let startY = outcome === 'victory' ? 135 : -135;
    let startScale = 0.48;
    const targetMedallionSize = questBlenderAnimUrl ? 168 : 156;

    if (outcome === 'defeat' && state.is_bot_game) {
        const botAvatar = document.getElementById('bot-opponent-avatar');
        if (botAvatar) {
            const botRect = botAvatar.getBoundingClientRect();
            const boardRect = boardContainer.getBoundingClientRect();
            if (botRect.width > 0 && boardRect.width > 0) {
                const boardCenterX = boardRect.left + boardRect.width / 2;
                const boardCenterY = boardRect.top + boardRect.height / 2 + 18;
                const botCenterX = botRect.left + botRect.width / 2;
                const botCenterY = botRect.top + botRect.height / 2;
                startX = Math.round(botCenterX - boardCenterX);
                startY = Math.round(botCenterY - boardCenterY);
                startScale = Math.max(0.32, Math.min(0.7, botRect.width / targetMedallionSize));
            }
        }
    }

    iconWrap.style.setProperty('--fx-start-x', `${startX}px`);
    iconWrap.style.setProperty('--fx-start-y', `${startY}px`);
    iconWrap.style.setProperty('--fx-start-scale', String(startScale));

    if (outcome === 'defeat') {
        boardContainer.classList.add('board-defeat-gray');
    }

    if (controls) {
        controls.classList.add('endgame-controls-waiting');
    }
    if (colorModal) {
        colorModal.classList.add('endgame-modal-waiting');
    }

    overlay.classList.remove('hidden', 'is-victory', 'is-defeat', 'is-arrived', 'is-shattered');
    overlay.classList.add(outcome === 'victory' ? 'is-victory' : 'is-defeat');

    // Double rAF pour déclencher proprement la transition GPU (glissement + agrandissement)
    endgameRafId = requestAnimationFrame(() => {
        endgameRafId = requestAnimationFrame(() => {
            endgameRafId = null;
            overlay.classList.add('is-arrived');
        });
    });

    if (outcome === 'defeat') {
        // ~0.6s de glissement vers le centre + ~0.8s au centre = 1.4s avant fissuration et brisure du texte « DÉFAITE »
        endgameShatterTimerId = setTimeout(() => {
            endgameShatterTimerId = null;
            overlay.classList.add('is-shattered');
        }, 1400);
    }

    // Révélation des boutons de fin de partie / sélecteur de revanche après ~1.5s
    endgameControlsTimerId = setTimeout(() => {
        endgameControlsTimerId = null;
        if (controls) controls.classList.remove('endgame-controls-waiting');
        if (colorModal) colorModal.classList.remove('endgame-modal-waiting');
    }, 1500);
}

let fairyWorker = null;
let fairyStWorker = null;
let fairyStReadyPromise = null;
let fairyStLineHandler = null;
let fairyStLastVariant = null;
let fairyStLastLevel = null;
let forceSingleThreadWasm = false;
let pendingBotReqId = 0;
let pendingBotKey = null;
let botDelayTimerId = null;

function showEngineError(message) {
    const text = message || 'Erreur moteur IA : Fairy-Stockfish non chargé';
    console.error(text);
    const banner = document.getElementById('engine-error-banner');
    if (banner) {
        banner.innerText = text;
        banner.classList.remove('hidden');
    }
    const statusEl = document.getElementById('status-message');
    if (statusEl) {
        statusEl.innerText = text;
    }
}

function clearEngineError() {
    const banner = document.getElementById('engine-error-banner');
    if (banner) {
        banner.innerText = '';
        banner.classList.add('hidden');
    }
}

function cancelPendingClientBotMove() {
    if (botDelayTimerId) {
        clearTimeout(botDelayTimerId);
        botDelayTimerId = null;
    }
    pendingBotKey = null;
    pendingBotReqId++;
}

function submitClientBotMove(move, promotion, startedAt, thinkMs) {
    clearEngineError();
    const elapsed = performance.now() - startedAt;
    const waitMs = Math.max(0, 150 - elapsed);
    if (botDelayTimerId) clearTimeout(botDelayTimerId);
    botDelayTimerId = setTimeout(() => {
        botDelayTimerId = null;
        const totalMs = Math.round(performance.now() - startedAt);
        window.__lastBotLatencyMs = totalMs;
        if (typeof console !== 'undefined' && console.debug) {
            console.debug(`[BotTiming] variant=${current_state?.variant} level=${current_state?.bot_level} worker_ms=${thinkMs ?? '?'} total_ms=${totalMs}`);
        }
        if (
            !current_state ||
            !current_state.is_client_bot_game ||
            current_state.status !== 'playing' ||
            current_state.turn !== current_state.bot_color ||
            !move
        ) {
            return;
        }
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                type: 'bot_move',
                move: move,
                promotion: promotion || 'Q',
            }));
        }
    }, waitMs);
}

// Helpers for direct single-thread Stockfish WASM worker (zero SharedArrayBuffer dependency)
const ST_FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];

function stFlattenMoves(map) {
    const out = [];
    if (!map) return out;
    if (Array.isArray(map)) return map;
    for (const k of Object.keys(map)) {
        if (Array.isArray(map[k])) out.push(...map[k]);
    }
    return out;
}

function stIsAttacked(board, tr, tc, attackerColor) {
    const byWhite = attackerColor === 'white';
    const pC = byWhite ? 'P' : 'p', nC = byWhite ? 'N' : 'n', bC = byWhite ? 'B' : 'b';
    const rC = byWhite ? 'R' : 'r', qC = byWhite ? 'Q' : 'q', kC = byWhite ? 'K' : 'k';
    const pr = byWhite ? tr + 1 : tr - 1;
    if (pr >= 0 && pr < 8) {
        if (tc > 0 && board[pr][tc - 1] === pC) return true;
        if (tc < 7 && board[pr][tc + 1] === pC) return true;
    }
    for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) {
        const nr = tr + dr, nc = tc + dc;
        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr][nc] === nC) return true;
    }
    for (const [dr, dc] of [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]) {
        const nr = tr + dr, nc = tc + dc;
        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr][nc] === kC) return true;
    }
    for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
        let nr = tr + dr, nc = tc + dc;
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
            const p = board[nr][nc];
            if (p) { if (p === rC || p === qC) return true; break; }
            nr += dr; nc += dc;
        }
    }
    for (const [dr, dc] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
        let nr = tr + dr, nc = tc + dc;
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
            const p = board[nr][nc];
            if (p) { if (p === bC || p === qC) return true; break; }
            nr += dr; nc += dc;
        }
    }
    return false;
}

function stBuildFen(payload) {
    const variant = payload.variant || 'classic';
    const turn = payload.turn || 'white';
    const botColor = payload.bot_color || turn;
    const board = payload.board.map(r => r.slice());
    let castlingStr = '-';
    if (variant === 'fog') {
        const oppColor = botColor === 'white' ? 'black' : 'white';
        const oppK = oppColor === 'white' ? 'K' : 'k';
        let hasOppK = false;
        const botPieces = [];
        for (let r = 0; r < 8; r++) {
            for (let c = 0; c < 8; c++) {
                if (board[r][c] === oppK) hasOppK = true;
                const p = board[r][c];
                if (p && ((botColor === 'white' && p === p.toUpperCase()) || (botColor === 'black' && p === p.toLowerCase()))) {
                    botPieces.push([r, c]);
                }
            }
        }
        if (!hasOppK) {
            let bestSq = null, bestDist = -1;
            for (let r = 0; r < 8; r++) {
                for (let c = 0; c < 8; c++) {
                    if ((!payload.vision_map || !payload.vision_map[r][c]) && board[r][c] === '' && !stIsAttacked(board, r, c, botColor)) {
                        let minD = 999;
                        for (const [br, bc] of botPieces) {
                            const d = Math.abs(br - r) + Math.abs(bc - c);
                            if (d < minD) minD = d;
                        }
                        if (minD > bestDist) { bestDist = minD; bestSq = [r, c]; }
                    }
                }
            }
            if (!bestSq) return null;
            board[bestSq[0]][bestSq[1]] = oppK;
        }
    } else if (payload.castling_rights) {
        let cs = '';
        for (const [color, hr, kC, rC, up] of [['white',7,'K','R',true], ['black',0,'k','r',false]]) {
            const ri = payload.castling_rights[color];
            if (!ri) continue;
            if (!board[hr].includes(kC)) continue;
            if (variant === 'chess960') {
                for (const sk of ['kingside', 'queenside']) {
                    const rc = ri[sk];
                    if (rc !== null && rc !== undefined && board[hr][rc] === rC) cs += up ? ST_FILES[rc].toUpperCase() : ST_FILES[rc];
                }
            } else {
                if (ri.kingside !== null && ri.kingside !== undefined && board[hr][ri.kingside] === rC) cs += up ? 'K' : 'k';
                if (ri.queenside !== null && ri.queenside !== undefined && board[hr][ri.queenside] === rC) cs += up ? 'Q' : 'q';
            }
        }
        castlingStr = cs || '-';
    }

    const rows = [];
    for (let r = 0; r < 8; r++) {
        let empty = 0, rowStr = '';
        for (let c = 0; c < 8; c++) {
            const p = board[r][c];
            if (!p) empty++;
            else { if (empty) { rowStr += String(empty); empty = 0; } rowStr += p; }
        }
        if (empty) rowStr += String(empty);
        rows.push(rowStr);
    }
    let boardPart = rows.join('/');
    if (variant === 'clubhouse' && payload.pockets) {
        boardPart += `[${(payload.pockets.white || []).map(p => p.toUpperCase()).join('')}${(payload.pockets.black || []).map(p => p.toLowerCase()).join('')}]`;
    }
    let epStr = '-';
    if (Array.isArray(payload.en_passant_target) && payload.en_passant_target.length === 2) {
        epStr = ST_FILES[payload.en_passant_target[1]] + String(8 - payload.en_passant_target[0]);
    }
    return `${boardPart} ${turn === 'white' ? 'w' : 'b'} ${castlingStr} ${epStr} 0 ${Math.max(1, Math.floor((payload.ply_count || 0) / 2) + 1)}`;
}

function stMatchUciMove(uciStr, legalMoves, variant, turn) {
    if (!uciStr || uciStr === '(none)') return null;
    if (uciStr.includes('@')) {
        const [rawP, sq] = uciStr.split('@');
        const c = ST_FILES.indexOf(sq[0]), r = 8 - parseInt(sq[1], 10);
        const expP = turn === 'white' ? rawP.toUpperCase() : rawP.toLowerCase();
        for (const m of legalMoves) {
            if (m.from === 'drop' && m.piece === expP && m.to[0] === r && m.to[1] === c) return { move: m, promotion: 'Q' };
        }
        return null;
    }
    if (uciStr.length < 4) return null;
    const fc = ST_FILES.indexOf(uciStr[0]), fr = 8 - parseInt(uciStr[1], 10);
    const tc = ST_FILES.indexOf(uciStr[2]), tr = 8 - parseInt(uciStr[3], 10);
    const promo = uciStr.length >= 5 && ['Q','R','B','N'].includes(uciStr[4].toUpperCase()) ? uciStr[4].toUpperCase() : 'Q';
    if (variant === 'chess960') {
        for (const m of legalMoves) {
            if (m.is_castling && m.from[0] === fr && m.from[1] === fc && m.rook_from && m.rook_from[0] === tr && m.rook_from[1] === tc) {
                return { move: m, promotion: promo };
            }
        }
    }
    for (const m of legalMoves) {
        if (Array.isArray(m.from) && m.from[0] === fr && m.from[1] === fc && m.to[0] === tr && m.to[1] === tc) {
            return { move: m, promotion: promo };
        }
    }
    return null;
}

function stWaitForLine(pred, timeoutMs, label) {
    return new Promise((resolve, reject) => {
        let done = false;
        const t = setTimeout(() => {
            if (!done) { done = true; fairyStLineHandler = null; reject(new Error(label)); }
        }, timeoutMs);
        fairyStLineHandler = (line) => {
            if (typeof line === 'string' && pred(line)) {
                if (!done) { done = true; clearTimeout(t); fairyStLineHandler = null; resolve(line); }
            }
        };
    });
}

async function ensureSingleThreadWorker() {
    if (fairyStWorker && fairyStReadyPromise) {
        await fairyStReadyPromise;
        return fairyStWorker;
    }
    fairyStReadyPromise = (async () => {
        const w = new Worker('/static/fairy-st/stockfish.wasm.js');
        w.onmessage = (e) => {
            const line = typeof e.data === 'string' ? e.data : '';
            if (fairyStLineHandler) fairyStLineHandler(line);
        };
        const uciWait = stWaitForLine((l) => l.trim() === 'uciok', 8000, 'Timeout UCI single-thread (uciok)');
        w.postMessage('uci');
        await uciWait;
        const readyWait = stWaitForLine((l) => l.trim() === 'readyok', 5000, 'Timeout UCI single-thread (readyok)');
        w.postMessage('isready');
        await readyWait;
        fairyStWorker = w;
        return w;
    })();
    try {
        return await fairyStReadyPromise;
    } catch (err) {
        fairyStReadyPromise = null;
        fairyStWorker = null;
        throw err;
    }
}

async function runSingleThreadSearch(reqId, payload) {
    const t0 = performance.now();
    const legalMoves = stFlattenMoves(payload.legal_moves);
    if (!legalMoves.length) return;
    if (legalMoves.length === 1) {
        if (reqId === pendingBotReqId) submitClientBotMove(legalMoves[0], 'Q', pendingBotStartTime, 0);
        return;
    }
    const variant = payload.variant || 'classic';
    const turn = payload.turn || 'white';
    const level = payload.bot_level || 'amateur';

    if (variant === 'fog') {
        const oppK = turn === 'white' ? 'k' : 'K';
        for (const m of legalMoves) {
            if (payload.board[m.to[0]][m.to[1]] === oppK) {
                if (reqId === pendingBotReqId) submitClientBotMove(m, 'Q', pendingBotStartTime, 0);
                return;
            }
        }
    }

    const fen = stBuildFen(payload);
    if (!fen) throw new Error('FEN invalide pour le moteur single-thread');

    const w = await ensureSingleThreadWorker();
    const vKey = variant === 'fog' ? 'classic' : variant;
    if (fairyStLastVariant !== vKey) {
        if (vKey === 'chess960') {
            w.postMessage('setoption name UCI_Variant value chess');
            w.postMessage('setoption name UCI_Chess960 value true');
        } else if (vKey === 'clubhouse') {
            w.postMessage('setoption name UCI_Variant value crazyhouse');
            w.postMessage('setoption name UCI_Chess960 value false');
        } else {
            w.postMessage('setoption name UCI_Variant value chess');
            w.postMessage('setoption name UCI_Chess960 value false');
        }
        fairyStLastVariant = vKey;
    }
    const lvlMap = {
        beginner: { skill: 20, movetime: 800, timeout: 4000 },
        gm: { skill: 16, movetime: 600, timeout: 3500 },
        im: { skill: 10, movetime: 400, timeout: 3000 },
        amateur: { skill: 1, movetime: 200, timeout: 2500 },
    };
    const cfg = lvlMap[level] || lvlMap.amateur;
    if (fairyStLastLevel !== level) {
        w.postMessage(`setoption name Skill Level value ${cfg.skill}`);
        fairyStLastLevel = level;
    }

    const readyWait = stWaitForLine((l) => l.trim() === 'readyok', 4000, 'Timeout UCI (readyok)');
    w.postMessage('isready');
    await readyWait;

    const bestWait = stWaitForLine((l) => l.startsWith('bestmove '), cfg.timeout, 'Timeout UCI (bestmove)');
    w.postMessage(`position fen ${fen}`);
    w.postMessage(`go movetime ${cfg.movetime}`);
    const line = await bestWait;
    const uciMove = line.trim().split(/\s+/)[1] || null;
    const matched = stMatchUciMove(uciMove, legalMoves, variant, turn);
    if (!matched) throw new Error(`Coup UCI non reconnu (${uciMove})`);
    if (reqId === pendingBotReqId) {
        submitClientBotMove(matched.move, matched.promotion, pendingBotStartTime, Math.round(performance.now() - t0));
    }
}

function shouldUseThreadedFairyWorker() {
    return (
        !forceSingleThreadWasm &&
        typeof SharedArrayBuffer !== 'undefined' &&
        Boolean(window.crossOriginIsolated)
    );
}

function ensureFairyWorker() {
    if (window.location.protocol === 'file:') {
        showEngineError('Erreur moteur IA : Fairy-Stockfish non chargé (ouvrez http://127.0.0.1:8000 au lieu de file://)');
        return null;
    }
    if (!shouldUseThreadedFairyWorker()) {
        return null;
    }
    if (fairyWorker) return fairyWorker;
    try {
        fairyWorker = new Worker('/fairy_worker.js');
    } catch (err) {
        console.warn('Worker NNUE indisponible, bascule vers Stockfish WASM single-thread :', err);
        forceSingleThreadWasm = true;
        fairyWorker = null;
        return null;
    }
    fairyWorker.onerror = (err) => {
        console.error('Erreur worker fairy_worker.js :', err);
        try { fairyWorker.terminate(); } catch (_) {}
        fairyWorker = null;
        forceSingleThreadWasm = true;
        if (current_state && current_state.is_client_bot_game && current_state.bot_turn_payload) {
            const reqId = pendingBotReqId;
            runSingleThreadSearch(reqId, current_state.bot_turn_payload).catch((stErr) => {
                showEngineError(`Erreur moteur IA : Fairy-Stockfish non chargé (${stErr.message || stErr})`);
            });
        } else {
            showEngineError('Erreur moteur IA : Fairy-Stockfish non chargé');
        }
    };
    fairyWorker.onmessage = (event) => {
        const msg = event.data || {};
        if (msg.type === 'engine_ready') {
            clearEngineError();
            return;
        }
        if (msg.type === 'engine_error') {
            console.error(msg.error);
            if (!forceSingleThreadWasm && current_state && current_state.is_client_bot_game && current_state.bot_turn_payload && msg.requestId === pendingBotReqId) {
                forceSingleThreadWasm = true;
                try { fairyWorker.terminate(); } catch (_) {}
                fairyWorker = null;
                runSingleThreadSearch(msg.requestId, current_state.bot_turn_payload).catch((stErr) => {
                    showEngineError(`Erreur moteur IA : Fairy-Stockfish non chargé (${stErr.message || stErr})`);
                });
                return;
            }
            showEngineError(msg.error || 'Erreur moteur IA : Fairy-Stockfish non chargé');
            return;
        }
        if (msg.type !== 'best_move') return;
        if (msg.requestId !== pendingBotReqId) return;
        submitClientBotMove(msg.move, msg.promotion || 'Q', msg._startedAt || pendingBotStartTime, msg.thinkMs);
    };
    return fairyWorker;
}

let pendingBotStartTime = 0;

function maybeDispatchClientBotTurn(state) {
    if (!state || !state.is_client_bot_game || !state.bot_turn_payload) {
        cancelPendingClientBotMove();
        return;
    }
    if (window.location.protocol === 'file:') {
        showEngineError('Erreur moteur IA : Fairy-Stockfish non chargé (ouvrez http://127.0.0.1:8000 au lieu de file://)');
        return;
    }
    const payload = state.bot_turn_payload;
    const key = `${game_room}_${payload.ply_count}_${payload.turn}_${JSON.stringify(state.last_move || null)}`;
    if (key === pendingBotKey) return;

    cancelPendingClientBotMove();
    pendingBotKey = key;
    const reqId = pendingBotReqId;
    pendingBotStartTime = performance.now();

    const worker = ensureFairyWorker();
    if (worker) {
        worker.postMessage({
            type: 'compute_move',
            requestId: reqId,
            payload: payload,
        });
    } else {
        runSingleThreadSearch(reqId, payload).catch((err) => {
            showEngineError(`Erreur moteur IA : Fairy-Stockfish non chargé (${err && err.message ? err.message : err})`);
        });
    }
}

function syncCreateButtonLabel() {
    const createBtn = document.getElementById('create-game-btn');
    const variant = document.getElementById('variant-select')?.value;
    const oppSelect = document.getElementById('bataille-opponent-select');
    const oppMode = oppSelect?.value;
    const levelWrapper = document.getElementById('bot-level-wrapper');
    const levelSelect = document.getElementById('bot-level-select');
    const amateurPreview = document.getElementById('amateur-bot-preview-avatar');
    const botOpt = oppSelect?.querySelector('option[value="bot_1200"]');

    const hasLevelSelector = CLIENT_BOT_VARIANTS.includes(variant) || variant === 'hidden_queen' || variant === 'clash_chess';

    if (botOpt) {
        botOpt.innerText = hasLevelSelector
            ? 'Solo vs Bot'
            : 'Solo vs Bot (Amateur ~1200 Elo)';
    }
    if (levelSelect) {
        const isHq = variant === 'hidden_queen';
        const isClash = variant === 'clash_chess';
        Array.from(levelSelect.options).forEach((opt) => {
            let allowed = true;
            if (isHq) {
                allowed = opt.value === 'amateur' || opt.value === 'im' || opt.value === 'gm';
            } else if (isClash) {
                allowed = opt.value === 'amateur' || opt.value === 'im';
            }
            opt.hidden = !allowed;
            opt.disabled = !allowed;
            if (opt.value === 'gm') {
                opt.textContent = isHq ? 'Grand Maître (~2600 Elo)' : 'Grand Maître (~2650 Elo)';
            }
        });
        if (isHq && !['amateur', 'im', 'gm'].includes(levelSelect.value)) {
            levelSelect.value = 'amateur';
        } else if (isClash && !['amateur', 'im'].includes(levelSelect.value)) {
            levelSelect.value = 'amateur';
        }
        updateMenuBotPreview();
    }
    if (levelWrapper) {
        levelWrapper.classList.toggle('hidden', !(hasLevelSelector && oppMode === 'bot_1200'));
    }
    if (amateurPreview) {
        const showAmateurAvatar = !hasLevelSelector && BOT_SUPPORTED_VARIANTS.includes(variant) && oppMode === 'bot_1200';
        amateurPreview.classList.toggle('hidden', !showAmateurAvatar);
    }
    if (!createBtn) return;
    if (BOT_SUPPORTED_VARIANTS.includes(variant) && oppMode === 'bot_1200') {
        createBtn.innerText = 'Jouer contre le Bot';
    } else {
        createBtn.innerText = 'Créer un salon';
    }
}

function updateLobbyDemo(variant) {
    if (demoLoopIntervalId) {
        clearInterval(demoLoopIntervalId);
        demoLoopIntervalId = null;
    }
    const visualEl = document.getElementById('variant-demo-visual');
    const descEl = document.getElementById('variant-desc-text');
    const clockWrapper = document.getElementById('clock-select-wrapper');
    const batailleWrapper = document.getElementById('bataille-mode-wrapper');
    if (clockWrapper) {
        clockWrapper.classList.toggle('hidden', variant === 'clash_chess');
    }
    if (batailleWrapper) {
        batailleWrapper.classList.toggle('hidden', !BOT_SUPPORTED_VARIANTS.includes(variant));
    }
    syncCreateButtonLabel();
    if (!visualEl || !descEl) return;

    if (VARIANT_DEMOS[variant]) {
        demoCurrentStep = 0;
        visualEl.classList.remove('hidden');
        descEl.classList.add('hidden');
        renderDemoStep(variant);
        demoLoopIntervalId = setInterval(() => {
            demoCurrentStep += 1;
            renderDemoStep(variant);
        }, 1700);
    } else {
        visualEl.classList.add('hidden');
        descEl.classList.remove('hidden');
        descEl.innerText = VARIANT_DESCRIPTIONS[variant] || '';
    }
}

document.addEventListener('DOMContentLoaded', () => {
    if (window.location.protocol === 'file:') {
        const warnEl = document.getElementById('file-protocol-warning');
        if (warnEl) warnEl.classList.remove('hidden');
        console.error('index.html a été ouvert via file://. Lancez "python app.py" puis ouvrez http://127.0.0.1:8000.');
    }
    initUI();
    if (game_room && player_color) joinGame(game_room, player_color);
});

function initUI() {
    SoundEngine.syncButtons();
    const variantSelect = document.getElementById('variant-select');
    if (variantSelect) {
        updateLobbyDemo(variantSelect.value);
        variantSelect.addEventListener('change', (e) => updateLobbyDemo(e.target.value));
    }
    const batailleOpponentSelect = document.getElementById('bataille-opponent-select');
    if (batailleOpponentSelect) {
        batailleOpponentSelect.addEventListener('change', syncCreateButtonLabel);
    }
    const botLevelSelect = document.getElementById('bot-level-select');
    if (botLevelSelect) {
        botLevelSelect.addEventListener('change', updateMenuBotPreview);
    }
    const colorSelect = document.getElementById('color-select');
    if (colorSelect) {
        colorSelect.addEventListener('change', updateMenuBotPreview);
    }
    updateMenuBotPreview();

    ['sound-toggle-header-btn', 'sound-toggle-lobby-btn', 'sound-toggle-btn'].forEach(id => {
        const btn = document.getElementById(id);
        if (btn) btn.addEventListener('click', () => SoundEngine.toggleMute());
    });

    document.getElementById('create-game-btn').addEventListener('click', async () => {
        const variant = document.getElementById('variant-select').value;
        const chosenColor = document.getElementById('color-select').value;
        const clockVal = variant === 'clash_chess' ? '0' : (document.getElementById('clock-select')?.value || '0');
        const isBot = BOT_SUPPORTED_VARIANTS.includes(variant) && document.getElementById('bataille-opponent-select')?.value === 'bot_1200';
        const botLevel = document.getElementById('bot-level-select')?.value || 'amateur';
        try {
            const response = await fetch(
                `${API_URL}/create_room?variant=${encodeURIComponent(variant)}&color=${encodeURIComponent(chosenColor)}&clock=${encodeURIComponent(clockVal)}&lobby=${isBot ? 'false' : 'true'}&bot=${isBot ? 'true' : 'false'}&bot_level=${encodeURIComponent(botLevel)}`,
                { method: 'POST' }
            );
            const data = await response.json();
            player_color = data.host_color || 'white';
            sessionStorage.setItem('chess_player_color', player_color);
            joinGame(data.room_id, player_color);
        } catch (e) { console.error("Erreur création room", e); }
    });

    document.getElementById('lobby-copy-link-btn').addEventListener('click', () => {
        const linkInput = document.getElementById('lobby-share-link');
        linkInput.select();
        document.execCommand('copy');
        alert("Lien copié !");
    });

    // Leader live configuration controls inside persistent lobby
    const sendLobbyConfig = () => {
        const variantEl = document.getElementById('lobby-variant-select');
        const colorEl = document.getElementById('lobby-color-select');
        const clockEl = document.getElementById('lobby-clock-select');
        const clockWrap = document.getElementById('lobby-clock-select-wrapper');
        if (!variantEl || !colorEl || !clockEl) return;
        const variant = variantEl.value;
        if (clockWrap) clockWrap.classList.toggle('hidden', variant === 'clash_chess');
        const clockVal = variant === 'clash_chess' ? 0 : parseInt(clockEl.value || '0', 10);
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                type: 'lobby_config',
                variant,
                leader_color: colorEl.value,
                clock: clockVal
            }));
        }
    };
    ['lobby-variant-select', 'lobby-color-select', 'lobby-clock-select'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', sendLobbyConfig);
    });

    document.getElementById('lobby-launch-btn').addEventListener('click', () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'lobby_launch' }));
        }
    });

    document.getElementById('lobby-guest-ready-btn').addEventListener('click', () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'lobby_guest_ready' }));
        }
    });
    
    document.getElementById('lobby-cancel-btn').addEventListener('click', leaveSession);
    document.getElementById('resign-btn').addEventListener('click', () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'resign' }));
        }
    });

    document.getElementById('return-lobby-btn').addEventListener('click', () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'return_to_lobby' }));
        }
    });

    const homeBtn = document.getElementById('home-btn');
    if (homeBtn) {
        homeBtn.addEventListener('click', leaveSession);
    }

    document.querySelectorAll('.rematch-color-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            resetEndgameAnimation(false);
            const chosenColor = e.currentTarget.dataset.rematchColor;
            if (ws && ws.readyState === WebSocket.OPEN && chosenColor) {
                ws.send(JSON.stringify({ type: 'rematch_choose_color', color: chosenColor }));
            }
        });
    });

    document.getElementById('rematch-btn').addEventListener('click', () => {
        resetEndgameAnimation(false);
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'request_rematch' }));
        }
    });

    // History navigation buttons & keyboard arrows
    const stepHistory = (delta) => {
        if (!current_state || current_state.status !== 'game_over' || !Array.isArray(current_state.history) || !current_state.history.length) return;
        const maxIdx = current_state.history.length - 1;
        const cur = historyIndex === null ? maxIdx : historyIndex;
        historyIndex = Math.max(0, Math.min(maxIdx, cur + delta));
        renderBoard();
    };
    document.getElementById('hist-first-btn').addEventListener('click', () => {
        if (!current_state || !current_state.history || !current_state.history.length) return;
        historyIndex = 0;
        renderBoard();
    });
    document.getElementById('hist-prev-btn').addEventListener('click', () => stepHistory(-1));
    document.getElementById('hist-next-btn').addEventListener('click', () => stepHistory(1));
    document.getElementById('hist-last-btn').addEventListener('click', () => {
        if (!current_state || !current_state.history || !current_state.history.length) return;
        historyIndex = current_state.history.length - 1;
        renderBoard();
    });

    window.addEventListener('keydown', (e) => {
        if (!current_state || current_state.status !== 'game_over' || !Array.isArray(current_state.history)) return;
        const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        if (e.key === 'ArrowLeft') {
            e.preventDefault();
            stepHistory(-1);
        } else if (e.key === 'ArrowRight') {
            e.preventDefault();
            stepHistory(1);
        }
    });

    // 3 Fog of War post-game vision eye buttons
    document.querySelectorAll('.fog-eye-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            fogVisionMode = e.currentTarget.dataset.vision || 'omniscient';
            document.querySelectorAll('.fog-eye-btn').forEach(b => {
                b.classList.toggle('active', b.dataset.vision === fogVisionMode);
            });
            renderBoard();
        });
    });
    
    document.getElementById('bataille-ready-btn').addEventListener('click', () => {
        if (current_state && current_state.bataille_bench.length === 0) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'bataille_ready' }));
            }
        } else {
            alert("Placez toutes vos pièces d'abord !");
        }
    });

    document.querySelectorAll('.promo-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const piece = e.currentTarget.dataset.piece;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'promote', piece: piece }));
                SoundEngine.playClassicPromote();
            }
        });
    });

    initClashUI();
}

function leaveSession() {
    resetEndgameAnimation();
    cancelPendingClientBotMove();
    clearEngineError();
    if (fairyWorker) {
        try {
            fairyWorker.terminate();
        } catch (e) {}
        fairyWorker = null;
    }
    if (fairyStWorker) {
        try {
            fairyStWorker.terminate();
        } catch (e) {}
        fairyStWorker = null;
        fairyStReadyPromise = null;
        fairyStLineHandler = null;
        fairyStLastVariant = null;
        fairyStLastLevel = null;
    }
    if (ws && ws.readyState === WebSocket.OPEN) {
        try {
            ws.close();
        } catch (e) {}
    }
    sessionStorage.removeItem('chess_room_id');
    sessionStorage.removeItem('chess_player_color');
    localStorage.removeItem('chess_room_id');
    localStorage.removeItem('chess_player_color');
    window.location.href = window.location.pathname;
}

function renderLobby(state) {
    resetEndgameAnimation();
    if (clashModeActive) {
        exitClashMode();
    }
    historyIndex = null;
    selected_pos = null;
    clockSnapshot = null;
    lastAudioMoveSignature = null;

    document.getElementById('lobby-area').classList.remove('hidden');
    document.getElementById('game-area').classList.add('hidden');
    document.getElementById('countdown-overlay').classList.add('hidden');
    document.getElementById('rematch-color-modal').classList.add('hidden');
    document.getElementById('history-nav-bar').classList.add('hidden');
    document.getElementById('fog-vision-controls').classList.add('hidden');

    const roleBadge = document.getElementById('lobby-role-badge');
    const leaderConfigEl = document.getElementById('lobby-leader-config');
    const guestViewEl = document.getElementById('lobby-guest-view');
    const launchBtn = document.getElementById('lobby-launch-btn');
    const guestReadyBtn = document.getElementById('lobby-guest-ready-btn');
    const lobbyStatusEl = document.getElementById('lobby-status');

    const cfg = state.lobby_config || { variant: state.variant || 'classic', clock: 0, leader_color: 'random' };
    const isLeader = Boolean(state.is_leader);
    const hasTwoPlayers = (state.players_count || 0) >= 2;

    if (isLeader) {
        roleBadge.innerHTML = `${UI_ICONS.crown}<span>Vous êtes le Leader</span>`;
        roleBadge.classList.remove('is-guest');
        leaderConfigEl.classList.remove('hidden');
        guestViewEl.classList.add('hidden');

        const varEl = document.getElementById('lobby-variant-select');
        const colEl = document.getElementById('lobby-color-select');
        const clkEl = document.getElementById('lobby-clock-select');
        const clkWrap = document.getElementById('lobby-clock-select-wrapper');
        if (varEl) varEl.value = cfg.variant || 'classic';
        if (colEl) colEl.value = cfg.leader_color || 'random';
        if (clkEl) clkEl.value = String(cfg.clock || 0);
        if (clkWrap) clkWrap.classList.toggle('hidden', cfg.variant === 'clash_chess');

        launchBtn.disabled = !hasTwoPlayers || Boolean(state.leader_launched);
        launchBtn.innerHTML = state.leader_launched
            ? `${UI_ICONS.hourglass}<span>En attente que l'invité soit prêt...</span>`
            : '<span>Lancer / Jouer</span>';
    } else {
        roleBadge.innerText = 'Invité';
        roleBadge.classList.add('is-guest');
        leaderConfigEl.classList.add('hidden');
        guestViewEl.classList.remove('hidden');

        const varName = VARIANT_NAMES[cfg.variant] || cfg.variant;
        const clockName = cfg.variant === 'clash_chess'
            ? '5 min (Temps Réel)'
            : (cfg.clock === 180 ? '3 min' : (cfg.clock === 300 ? '5 min' : 'Sans pendule'));
        const leaderColorLabel = cfg.leader_color === 'white'
            ? 'Blancs (vous : Noirs)'
            : (cfg.leader_color === 'black' ? 'Noirs (vous : Blancs)' : 'Aléatoire');
        document.getElementById('lobby-guest-summary').innerHTML =
            `Mode : <strong>${varName}</strong><br>Pendule : <strong>${clockName}</strong><br>Camp du Leader : <strong>${leaderColorLabel}</strong>`;

        if (state.leader_launched && hasTwoPlayers) {
            guestReadyBtn.classList.remove('hidden');
            guestReadyBtn.disabled = false;
        } else {
            guestReadyBtn.classList.add('hidden');
        }
    }

    if (!hasTwoPlayers) {
        lobbyStatusEl.innerHTML = `${UI_ICONS.hourglass}<span>En attente d'un second joueur dans le salon...</span>`;
    } else if (state.leader_launched) {
        lobbyStatusEl.innerHTML = isLeader
            ? `${UI_ICONS.hourglass}<span>Partie lancée ! En attente du clic « Prêt ! » de l'invité...</span>`
            : '<span>Le Leader lance la partie — cliquez sur « Prêt ! » pour démarrer !</span>';
    } else {
        lobbyStatusEl.innerHTML = isLeader
            ? '<span>Adversaire connecté ! Configurez la partie puis cliquez sur Lancer.</span>'
            : `${UI_ICONS.hourglass}<span>En attente que le Leader lance la partie...</span>`;
    }
}

function formatClassicClock(seconds) {
    const s = Math.max(0, Math.ceil(seconds));
    const mins = Math.floor(s / 60);
    const secs = s % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function updateClocksDisplay() {
    const pEl = document.getElementById('player-clock');
    const oEl = document.getElementById('opponent-clock');
    if (!pEl || !oEl) return;

    if (!current_state || !current_state.clocks || current_state.variant === 'clash_chess') {
        pEl.classList.add('hidden');
        oEl.classList.add('hidden');
        return;
    }

    pEl.classList.remove('hidden');
    oEl.classList.remove('hidden');

    const oppColor = player_color === 'white' ? 'black' : 'white';
    const dtSec = clockSnapshot && current_state.clock_active_turn
        ? Math.max(0, (performance.now() - clockSnapshotTime) / 1000)
        : 0;

    let myTime = current_state.clocks[player_color] ?? 0;
    let oppTime = current_state.clocks[oppColor] ?? 0;
    if (current_state.clock_active_turn === player_color) myTime = Math.max(0, myTime - dtSec);
    if (current_state.clock_active_turn === oppColor) oppTime = Math.max(0, oppTime - dtSec);

    pEl.innerText = formatClassicClock(myTime);
    oEl.innerText = formatClassicClock(oppTime);

    pEl.classList.toggle('clock-active', current_state.clock_active_turn === player_color);
    oEl.classList.toggle('clock-active', current_state.clock_active_turn === oppColor);
    pEl.classList.toggle('clock-low', myTime <= 20 && myTime > 0);
    oEl.classList.toggle('clock-low', oppTime <= 20 && oppTime > 0);
}

function updateCountdownUI(state) {
    const overlay = document.getElementById('countdown-overlay');
    const numEl = document.getElementById('countdown-number');
    if (!overlay || !numEl) return;
    if (state && state.countdown && state.countdown > 0) {
        numEl.innerText = String(state.countdown);
        overlay.classList.remove('hidden');
    } else {
        overlay.classList.add('hidden');
    }
}

function updateRematchUI(state) {
    const rematchBtn = document.getElementById('rematch-btn');
    const returnLobbyBtn = document.getElementById('return-lobby-btn');
    const homeBtn = document.getElementById('home-btn');
    const resignBtn = document.getElementById('resign-btn');
    const rematchStatus = document.getElementById('rematch-status');
    const colorModal = document.getElementById('rematch-color-modal');
    if (!rematchBtn || !rematchStatus || !resignBtn || !returnLobbyBtn || !colorModal) return;

    const isGameOver = Boolean(state && state.status === 'game_over');
    resignBtn.classList.toggle('hidden', !state || isGameOver || Boolean(state.in_lobby));
    if (homeBtn) {
        homeBtn.classList.toggle('hidden', !state || !state.is_bot_game || Boolean(state.in_lobby));
    }

    if (!state || !isGameOver) {
        rematchBtn.classList.add('hidden');
        rematchBtn.disabled = false;
        returnLobbyBtn.classList.add('hidden');
        colorModal.classList.add('hidden');
        rematchStatus.classList.add('hidden');
        rematchStatus.innerText = '';
        return;
    }

    returnLobbyBtn.classList.toggle('hidden', !state.is_leader || Boolean(state.is_bot_game));

    if (state.rematch_chooser) {
        rematchBtn.classList.add('hidden');
        if (state.rematch_chooser === player_color) {
            colorModal.classList.remove('hidden');
            rematchStatus.classList.remove('hidden');
            rematchStatus.innerText = 'Vous avez perdu — choisissez votre couleur pour la revanche !';
        } else {
            colorModal.classList.add('hidden');
            rematchStatus.classList.remove('hidden');
            rematchStatus.innerText = "L'adversaire (perdant) choisit sa couleur pour la revanche...";
        }
        return;
    }

    colorModal.classList.add('hidden');
    const reqs = Array.isArray(state.rematch_requests) ? state.rematch_requests : [];
    const oppColor = player_color === 'white' ? 'black' : 'white';
    const iRequested = reqs.includes(player_color);
    const oppRequested = reqs.includes(oppColor);

    rematchBtn.classList.remove('hidden');
    rematchBtn.disabled = iRequested;
    if (iRequested && !oppRequested) {
        rematchStatus.classList.remove('hidden');
        rematchStatus.innerText = "En attente de l'adversaire...";
    } else if (oppRequested && !iRequested) {
        rematchStatus.classList.remove('hidden');
        rematchStatus.innerText = "L'adversaire veut rejouer !";
    } else {
        rematchStatus.classList.add('hidden');
        rematchStatus.innerText = '';
    }
}

function joinGame(room_id, color) {
    game_room = room_id;
    player_color = color;
    sessionStorage.setItem('chess_room_id', game_room);
    
    if (demoLoopIntervalId) {
        clearInterval(demoLoopIntervalId);
        demoLoopIntervalId = null;
    }

    document.getElementById('header').classList.add('hidden');
    const shareUrl = new URL(window.location.href);
    shareUrl.searchParams.set('join', room_id);
    document.getElementById('lobby-share-link').value = shareUrl.toString();
    document.getElementById('room-id-display').innerText = room_id;
    const lobbyStatusEl = document.getElementById('lobby-status');
    if (player_color === 'white' || player_color === 'black') {
        const sideName = player_color === 'white' ? 'Blancs' : 'Noirs';
        lobbyStatusEl.innerHTML = `${UI_ICONS.hourglass}<span>En attente de l'adversaire... (Vous jouez les ${sideName})</span>`;
    } else {
        lobbyStatusEl.innerHTML = `${UI_ICONS.hourglass}<span>En attente de l'adversaire...</span>`;
    }
    document.getElementById('lobby-area').classList.remove('hidden');

    if (clockTickIntervalId) clearInterval(clockTickIntervalId);
    clockTickIntervalId = setInterval(updateClocksDisplay, 150);

    ws = new WebSocket(`${WS_URL}/${game_room}/${player_color}`);
    ws.onmessage = (event) => {
        const incoming = JSON.parse(event.data);
        if (incoming && incoming.type === 'clash_action_rejected') {
            handleClashActionRejected(incoming);
            return;
        }
        const prevStatus = current_state ? current_state.status : null;
        const prevBoardPieces = (current_state && current_state.board)
            ? current_state.board.flat().filter(Boolean).length
            : null;
        current_state = incoming;

        if (
            (current_state.assigned_color === 'white' || current_state.assigned_color === 'black') &&
            player_color !== current_state.assigned_color
        ) {
            player_color = current_state.assigned_color;
            sessionStorage.setItem('chess_player_color', player_color);
            if (clashModeActive && !current_state.in_lobby) {
                enterClashMode();
            }
        }

        if (current_state.in_lobby) {
            renderLobby(current_state);
            return;
        }

        document.getElementById('lobby-area').classList.add('hidden');
        document.getElementById('game-area').classList.remove('hidden');
        document.getElementById('variant-title').innerText = "Mode : " + (VARIANT_NAMES[current_state.variant] || current_state.variant);

        updateCountdownUI(current_state);
        updateRematchUI(current_state);
        updateBotOpponentUI(current_state);
        updateEndgameAnimation(current_state);

        if (current_state.variant === 'clash_chess' && current_state.clash) {
            document.getElementById('history-nav-bar').classList.add('hidden');
            document.getElementById('fog-vision-controls').classList.add('hidden');
            updateClocksDisplay();
            handleClashStateUpdate(current_state);
            return;
        }
        if (clashModeActive) {
            exitClashMode();
        }

        // Classic chess audio feedback on new move
        const lm = current_state.last_move;
        const moveSig = lm ? `${JSON.stringify(lm)}_${current_state.turn}_${current_state.status}` : null;
        if (moveSig && moveSig !== lastAudioMoveSignature && prevStatus !== null) {
            const curBoardPieces = current_state.board ? current_state.board.flat().filter(Boolean).length : null;
            const wasCapture = prevBoardPieces !== null && curBoardPieces !== null && curBoardPieces < prevBoardPieces;
            const isCastle = lm && Array.isArray(lm.from) && Array.isArray(lm.to) && Math.abs(lm.to[1] - lm.from[1]) >= 2 && (lm.from[0] === 0 || lm.from[0] === 7);
            if (current_state.in_check) {
                SoundEngine.playClassicCheck();
            } else if (isCastle) {
                SoundEngine.playClassicCastle();
            } else if (wasCapture) {
                SoundEngine.playClassicCapture();
            } else {
                SoundEngine.playClassicMove();
            }
        }
        lastAudioMoveSignature = moveSig;
        lastAudioStatus = current_state.status;

        // Clock snapshot
        clockSnapshot = current_state.clocks;
        clockSnapshotTime = performance.now();
        updateClocksDisplay();

        // History review initialization when transitioning to game_over
        if (current_state.status === 'game_over' && Array.isArray(current_state.history) && current_state.history.length > 0) {
            if (prevStatus !== 'game_over' || historyIndex === null) {
                historyIndex = current_state.history.length - 1;
                fogVisionMode = 'omniscient';
                document.querySelectorAll('.fog-eye-btn').forEach(b => {
                    b.classList.toggle('active', b.dataset.vision === 'omniscient');
                });
            }
        } else {
            historyIndex = null;
        }

        updateStatus();
        renderBoard();
        if (current_state.is_client_bot_game) {
            if (window.location.protocol !== 'file:') {
                const w = ensureFairyWorker();
                if (w) {
                    w.postMessage({ type: 'warmup' });
                } else {
                    ensureSingleThreadWorker().catch((err) => {
                        showEngineError(`Erreur moteur IA : Fairy-Stockfish non chargé (${err.message || err})`);
                    });
                }
            }
            maybeDispatchClientBotTurn(current_state);
        } else {
            cancelPendingClientBotMove();
            clearEngineError();
        }
    };
    ws.onclose = () => {
        document.getElementById('status-message').innerText = "Déconnecté. Rafraîchissez pour reconnecter.";
    };
}

function updateStatus() {
    const go = document.getElementById('game-over-message');
    const histBar = document.getElementById('history-nav-bar');
    const fogBar = document.getElementById('fog-vision-controls');

    if (current_state.status === 'game_over') {
        go.classList.remove('hidden');
        if (current_state.win_reason === 'timeout') {
            const winLabel = current_state.winner === 'white' ? 'BLANCS' : 'NOIRS';
            go.innerText = `Temps écoulé ! Victoire des ${winLabel} !`;
        } else if (current_state.win_reason === 'resign') {
            const winLabel = current_state.winner === 'white' ? 'BLANCS' : 'NOIRS';
            go.innerText = `Victoire des ${winLabel} par forfait !`;
        } else {
            go.innerText = current_state.winner === 'draw' ? "Match Nul / Égalité parfaite !" : `Victoire du joueur : ${current_state.winner.toUpperCase()} !`;
        }
        document.getElementById('status-message').innerText = "Partie terminée";
        document.getElementById('promotion-modal').classList.add('hidden');
        document.getElementById('hidden-queen-overlay').classList.add('hidden');
        if (Array.isArray(current_state.history) && current_state.history.length > 0) {
            histBar.classList.remove('hidden');
            if (current_state.variant === 'fog') {
                fogBar.classList.remove('hidden');
            } else {
                fogBar.classList.add('hidden');
            }
        }
        return;
    } else {
        go.classList.add('hidden');
        histBar.classList.add('hidden');
        fogBar.classList.add('hidden');
    }
    
    if (current_state.status === 'awaiting_promotion') {
        if (current_state.turn === player_color) {
            document.querySelectorAll('.promo-btn').forEach(btn => {
                btn.innerHTML = getPieceSvgMarkup(btn.dataset.piece, player_color);
            });
            document.getElementById('promotion-modal').classList.remove('hidden');
            document.getElementById('status-message').innerText = "Choisissez votre promotion !";
        } else {
            document.getElementById('status-message').innerText = "L'adversaire choisit sa promotion...";
        }
        return;
    } else {
        document.getElementById('promotion-modal').classList.add('hidden');
    }

    if (current_state.countdown && current_state.countdown > 0) {
        document.getElementById('status-message').innerText = `Début de la partie dans ${current_state.countdown}...`;
        return;
    }
    
    const myTurn = current_state.turn === player_color;
    let msg = myTurn
        ? "C'est à vous de jouer"
        : (current_state.is_client_bot_game
            ? "Réflexion du Bot..."
            : (current_state.is_bot_game ? "Réflexion du Bot (1200 Elo)..." : "Tour de l'adversaire"));
    
    if (current_state.variant === 'bataille') {
        if (!current_state.bataille_ready[player_color]) msg = "Phase de placement !";
        else if (!current_state.bataille_ready[player_color === 'white' ? 'black' : 'white']) msg = "Adversaire place ses pièces...";
    }
    if (current_state.variant === 'hidden_queen' && !current_state.hq_chosen) {
        msg = "Choisissez votre Dame Cachée (pion surligné) !";
        document.getElementById('hidden-queen-overlay').classList.remove('hidden');
    } else {
        document.getElementById('hidden-queen-overlay').classList.add('hidden');
    }

    const hqNoticeEl = document.getElementById('hq-capture-notice');
    if (hqNoticeEl) {
        if (current_state.variant === 'hidden_queen' && current_state.hq_captured_notice) {
            hqNoticeEl.innerText = current_state.hq_captured_notice;
            hqNoticeEl.classList.remove('hidden');
        } else if (current_state.variant === 'hidden_queen' && current_state.hq_captured && current_state.hq_captured[player_color]) {
            hqNoticeEl.innerText = "Votre Dame cachée a été capturée !";
            hqNoticeEl.classList.remove('hidden');
        } else {
            hqNoticeEl.classList.add('hidden');
        }
    }
    document.getElementById('status-message').innerText = msg;
}

function renderBoard() {
    const table = document.getElementById('chessboard');
    table.innerHTML = '';
    const isReversed = player_color === 'black';
    const isBataillePlacement =
        current_state.variant === 'bataille' &&
        current_state.bataille_ready &&
        !(current_state.bataille_ready.white && current_state.bataille_ready.black);

    // Determine displayed board, vision_map, and last_move (live vs post-game history)
    let displayBoard = current_state.board;
    let displayVision = current_state.vision_map;
    let displayLastMove = current_state.last_move;

    if (current_state.status === 'game_over' && Array.isArray(current_state.history) && current_state.history.length > 0) {
        const maxIdx = current_state.history.length - 1;
        const idx = historyIndex === null ? maxIdx : Math.max(0, Math.min(maxIdx, historyIndex));
        const entry = current_state.history[idx];
        displayBoard = entry.board;
        displayLastMove = entry.last_move;

        document.getElementById('hist-counter').innerText = `${idx} / ${maxIdx}`;
        document.getElementById('hist-first-btn').disabled = idx <= 0;
        document.getElementById('hist-prev-btn').disabled = idx <= 0;
        document.getElementById('hist-next-btn').disabled = idx >= maxIdx;
        document.getElementById('hist-last-btn').disabled = idx >= maxIdx;

        if (current_state.variant === 'fog') {
            if (fogVisionMode === 'white') displayVision = entry.vision_white;
            else if (fogVisionMode === 'black') displayVision = entry.vision_black;
            else displayVision = null; // Omniscient
        }
    }

    const isHqSelecting = current_state.variant === 'hidden_queen' && !current_state.hq_chosen && current_state.status !== 'game_over';

    for (let r = 0; r < 8; r++) {
        const rowData = isReversed ? 7 - r : r;
        const tr = document.createElement('tr');
        for (let c = 0; c < 8; c++) {
            const colData = isReversed ? 7 - c : c;
            let piece = displayBoard[rowData][colData];
            const td = document.createElement('td');
            td.className = ((rowData + colData) % 2 === 1) ? 'dark-square' : 'light-square';

            if (isBataillePlacement && r < 4) {
                td.classList.add('bataille-enemy-zone');
            }
            
            // Fog of war masking
            if (displayVision && !displayVision[rowData][colData]) {
                td.classList.add('fog-square');
                piece = '';
            }

            // Last move highlight (when visible)
            if (displayLastMove && current_state.variant !== 'clash_chess') {
                const lmFrom = displayLastMove.from;
                const lmTo = displayLastMove.to;
                const isLmFrom = Array.isArray(lmFrom) && lmFrom[0] === rowData && lmFrom[1] === colData;
                const isLmTo = Array.isArray(lmTo) && lmTo[0] === rowData && lmTo[1] === colData;
                if (isLmFrom || isLmTo) {
                    td.classList.add('last-move-square');
                }
            }

            // Highlight eligible pawns in Hidden Queen setup
            if (isHqSelecting && piece && piece.toLowerCase() === 'p') {
                const isOwnPawn = (player_color === 'white' && piece === 'P') || (player_color === 'black' && piece === 'p');
                if (isOwnPawn) {
                    td.classList.add('hq-eligible-pawn');
                }
            }
            
            // Highlight legal moves & explicit castling (both King dest & Rook)
            const keyStr = selected_pos ? (Array.isArray(selected_pos) ? `${selected_pos[0]},${selected_pos[1]}` : selected_pos) : null;
            if (keyStr && current_state.legal_moves && current_state.legal_moves[keyStr] && current_state.status !== 'game_over') {
                const moves = current_state.legal_moves[keyStr];
                for (let m of moves) {
                    if (m.to[0] === rowData && m.to[1] === colData) {
                        td.classList.add(m.is_capture ? 'highlight-capture' : 'highlight-move');
                    }
                    if (m.is_castling && m.rook_from && m.rook_from[0] === rowData && m.rook_from[1] === colData) {
                        td.classList.add('highlight-castling-rook');
                    }
                }
            }
            if (selected_pos && Array.isArray(selected_pos) && selected_pos[0] === rowData && selected_pos[1] === colData && current_state.status !== 'game_over') {
                td.classList.add('selected');
            }

            td.dataset.r = rowData;
            td.dataset.c = colData;
            td.addEventListener('click', onSquareClick);

            if (piece) {
                const span = document.createElement('span');
                span.className = 'square-content';
                span.innerHTML = getPieceSvgMarkup(piece);
                
                // Show secret crown badge to the owner of the Hidden Queen
                if (current_state.variant === 'hidden_queen' && current_state.my_hidden_queen && current_state.status !== 'game_over') {
                    const [hqr, hqc] = current_state.my_hidden_queen;
                    if (rowData === hqr && colData === hqc) {
                        const badge = document.createElement('span');
                        badge.className = 'hq-crown-badge';
                        badge.innerHTML = UI_ICONS.crown;
                        td.appendChild(badge);
                    }
                }

                td.appendChild(span);
            }
            tr.appendChild(td);
        }
        table.appendChild(tr);
    }
    renderPockets();
}

function renderPockets() {
    const benchArea = document.getElementById('bataille-setup-area');
    if (current_state.variant === 'bataille' && !current_state.bataille_ready[player_color]) {
        benchArea.classList.remove('hidden');
        const bench = document.getElementById('bataille-bench');
        bench.innerHTML = '';
        current_state.bataille_bench.forEach((p, idx) => {
            const div = document.createElement('div');
            div.className = 'pocket-piece';
            div.innerHTML = getPieceSvgMarkup(p);
            if (selected_pos === `bench_${idx}`) div.classList.add('selected');
            div.onclick = () => {
                selected_pos = `bench_${idx}`;
                renderBoard();
            };
            bench.appendChild(div);
        });
    } else {
        benchArea.classList.add('hidden');
    }

    const playerPocket = document.getElementById('player-pocket');
    const oppPocket = document.getElementById('opponent-pocket');
    playerPocket.innerHTML = ''; oppPocket.innerHTML = '';
    
    if (current_state.pockets) {
        playerPocket.classList.remove('hidden'); 
        oppPocket.classList.remove('hidden');
        
        const oppColor = player_color === 'white' ? 'black' : 'white';
        
        current_state.pockets[player_color].forEach(p => {
            const div = document.createElement('div');
            div.className = 'pocket-piece';
            div.innerHTML = getPieceSvgMarkup(p);
            
            if (current_state.variant === 'clubhouse') {
                if (selected_pos === `drop_${p}`) div.classList.add('selected');
                div.onclick = () => {
                    if (current_state.turn === player_color && current_state.status === 'playing') {
                        selected_pos = `drop_${p}`;
                        renderBoard();
                    }
                };
            }
            playerPocket.appendChild(div);
        });
        
        current_state.pockets[oppColor].forEach(p => {
            const div = document.createElement('div');
            div.className = 'pocket-piece';
            div.innerHTML = getPieceSvgMarkup(p);
            oppPocket.appendChild(div);
        });
    }
}

function onSquareClick(e) {
    const r = parseInt(e.currentTarget.dataset.r);
    const c = parseInt(e.currentTarget.dataset.c);
    const piece = current_state.board[r][c];

    // Bataille setup phase
    if (current_state.variant === 'bataille' && !current_state.bataille_ready[player_color]) {
        const allowedRanks = player_color === 'white' ? [4, 5, 6, 7] : [0, 1, 2, 3];
        if (typeof selected_pos === 'string' && selected_pos.startsWith('bench_') && allowedRanks.includes(r)) {
            const idx = parseInt(selected_pos.split('_')[1]);
            if (piece) return;
            const p = current_state.bataille_bench[idx];
            current_state.board[r][c] = p;
            current_state.bataille_bench.splice(idx, 1);
            selected_pos = null;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'bataille_place', board: current_state.board, bench: current_state.bataille_bench }));
            }
            renderBoard();
        } else if (piece && allowedRanks.includes(r) && ((player_color === 'white' && piece === piece.toUpperCase()) || (player_color === 'black' && piece === piece.toLowerCase()))) {
            current_state.bataille_bench.push(piece);
            current_state.board[r][c] = '';
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'bataille_place', board: current_state.board, bench: current_state.bataille_bench }));
            }
            renderBoard();
        }
        return;
    }

    // Hidden Queen setup phase (direct click on highlighted eligible pawn)
    if (current_state.variant === 'hidden_queen' && !current_state.hq_chosen) {
        if (piece && piece.toLowerCase() === 'p' && ((player_color === 'white' && piece === piece.toUpperCase()) || (player_color === 'black' && piece === piece.toLowerCase()))) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'hidden_queen_setup', pos: [r, c] }));
            }
        }
        return;
    }

    if (current_state.countdown && current_state.countdown > 0) return;
    if (current_state.turn !== player_color || current_state.status !== 'playing') return;

    if (selected_pos) {
        const keyStr = Array.isArray(selected_pos) ? `${selected_pos[0]},${selected_pos[1]}` : selected_pos;
        let moveFound = null;
        if (current_state.legal_moves && current_state.legal_moves[keyStr]) {
            for (let m of current_state.legal_moves[keyStr]) {
                if (m.to[0] === r && m.to[1] === c) {
                    moveFound = m;
                    break;
                }
                if (m.is_castling && m.rook_from && m.rook_from[0] === r && m.rook_from[1] === c) {
                    moveFound = m;
                    break;
                }
            }
        }

        if (moveFound) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'move', move: moveFound }));
            }
            selected_pos = null;
            return;
        }

        if (piece && ((player_color === 'white' && piece === piece.toUpperCase()) || (player_color === 'black' && piece === piece.toLowerCase()))) {
            selected_pos = [r, c];
            renderBoard();
        } else {
            selected_pos = null;
            renderBoard();
        }
    } else {
        if (piece && ((player_color === 'white' && piece === piece.toUpperCase()) || (player_color === 'black' && piece === piece.toLowerCase()))) {
            selected_pos = [r, c];
            renderBoard();
        }
    }
}

/* =========================================================================
   CLASH CHESS — REAL-TIME RENDERER (60 FPS), DECK DRAG & DROP, FX
   ========================================================================= */

function initClashUI() {
    document.querySelectorAll('.clash-promo-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            if (!clashModeActive || !clashSnapshot || !clashSnapshot.pending_promotions.length) return;
            const pending = clashSnapshot.pending_promotions[0];
            const chosen = e.currentTarget.dataset.piece;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({
                    type: 'clash_promote',
                    piece_id: pending.piece_id,
                    piece: chosen
                }));
            }
        });
    });

    document.querySelectorAll('.clash-deck-card').forEach(card => {
        card.addEventListener('pointerdown', onClashDeckPointerDown);
    });

    window.addEventListener('pointermove', onClashDeckPointerMove);
    window.addEventListener('pointerup', onClashDeckPointerUp);
    window.addEventListener('pointercancel', onClashDeckPointerCancel);
    window.addEventListener('keydown', onClashKeyDown);
    window.addEventListener('contextmenu', onClashContextMenu);
}

function cancelClashSelection() {
    if (clashDragState) {
        document.getElementById('clash-drag-ghost').classList.add('hidden');
        clearClashDropHover();
        clashDragState = null;
    }
    selectedClashDeckPiece = null;
    selectedClashPieceId = null;
    const previewEl = document.getElementById('clash-hover-preview');
    if (previewEl) previewEl.classList.add('hidden');
    if (clashSnapshot && clashSnapshot.started && current_state && current_state.status === 'playing') {
        document.getElementById('status-message').innerText = "Temps réel — Invoquez et déplacez librement !";
    }
    refreshClashBoardHighlights();
}

function onClashKeyDown(e) {
    if (!clashModeActive || !clashSnapshot || !clashSnapshot.started || !current_state || current_state.status !== 'playing') {
        return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (e.key === 'Escape') {
        e.preventDefault();
        cancelClashSelection();
        return;
    }

    const key = e.key.toLowerCase();
    const pieceType = CLASH_AZERTY_SHORTCUTS[key];
    if (!pieceType) return;

    e.preventDefault();
    const cost = CLASH_SPAWN_COSTS[pieceType] || 99;
    // Insensitive to keyboard shortcut when energy is insufficient.
    if (getLiveClashEnergy() + 1e-6 < cost) {
        return;
    }

    selectedClashPieceId = null;
    selectedClashDeckPiece = (selectedClashDeckPiece === pieceType) ? null : pieceType;
    const statusEl = document.getElementById('status-message');
    if (selectedClashDeckPiece) {
        statusEl.innerText = "Cliquez une case vide dans votre moitié de terrain (Échap / clic droit pour annuler)";
    } else {
        statusEl.innerText = "Temps réel — Invoquez et déplacez librement !";
    }
    refreshClashBoardHighlights();
}

function onClashContextMenu(e) {
    if (!clashModeActive) return;
    if (selectedClashDeckPiece || selectedClashPieceId || clashDragState) {
        e.preventDefault();
        cancelClashSelection();
    }
}

function enterClashMode() {
    clashModeActive = true;
    selectedClashDeckPiece = null;
    selectedClashPieceId = null;
    clashDragState = null;
    clashHoveredSquare = null;
    clashHoverPreviewKey = '';
    clashEnergyLastWhole = null;
    clashEnergySparks = [];
    clashCardWasAffordable = { p: null, n: null, b: null, r: null, q: null };
    seenClashEventIds.clear();
    clashParticles = [];
    clashShockwaves = [];

    document.getElementById('app-container').classList.add('clash-mode');
    document.getElementById('clash-hud').classList.remove('hidden');
    document.getElementById('clash-pieces-layer').classList.remove('hidden');
    document.getElementById('clash-hover-layer').classList.remove('hidden');
    document.getElementById('clash-hover-preview').classList.add('hidden');
    document.getElementById('clash-fx-canvas').classList.remove('hidden');
    document.getElementById('clash-controls-panel').classList.remove('hidden');
    document.getElementById('opponent-pocket').classList.add('hidden');
    document.getElementById('player-pocket').classList.add('hidden');
    document.getElementById('bataille-setup-area').classList.add('hidden');
    document.getElementById('hidden-queen-overlay').classList.add('hidden');
    document.getElementById('promotion-modal').classList.add('hidden');
    document.getElementById('game-over-message').classList.add('hidden');

    // Build static 8x8 board grid once so piece DOM animations stay silky at 60 FPS.
    const table = document.getElementById('chessboard');
    table.innerHTML = '';
    table.onpointerleave = () => {
        clashHoveredSquare = null;
        updateClashHoverPreview();
    };
    clashBoardCells = Array.from({ length: 8 }, () => new Array(8));
    const isReversed = player_color === 'black';

    for (let r = 0; r < 8; r++) {
        const rowData = isReversed ? 7 - r : r;
        const tr = document.createElement('tr');
        for (let c = 0; c < 8; c++) {
            const colData = isReversed ? 7 - c : c;
            const td = document.createElement('td');
            td.className = ((rowData + colData) % 2 === 1) ? 'dark-square' : 'light-square';
            td.dataset.r = rowData;
            td.dataset.c = colData;
            td.addEventListener('click', onClashSquareClick);
            td.addEventListener('pointerenter', () => {
                clashHoveredSquare = { row: rowData, col: colData };
                updateClashHoverPreview();
            });
            clashBoardCells[rowData][colData] = td;
            tr.appendChild(td);
        }
        table.appendChild(tr);
    }

    // Build 20 distinct energy segments once.
    const segContainer = document.getElementById('clash-energy-segments');
    segContainer.innerHTML = '';
    clashEnergySegNodes = [];
    for (let i = 0; i < 20; i++) {
        const seg = document.createElement('div');
        seg.className = 'clash-energy-seg';
        const fill = document.createElement('div');
        fill.className = 'clash-energy-seg-fill';
        seg.appendChild(fill);
        segContainer.appendChild(seg);
        clashEnergySegNodes.push({ seg, fill });
    }

    // Color deck & promotion glyphs to match player color.
    document.querySelectorAll('.clash-deck-card').forEach(card => {
        const pType = card.dataset.piece;
        const glyphEl = card.querySelector('.clash-card-glyph');
        glyphEl.innerHTML = getPieceSvgMarkup(pType, player_color);
        card.classList.remove('card-unlock-pulse');
    });

    document.querySelectorAll('.clash-promo-btn').forEach(btn => {
        btn.innerHTML = getPieceSvgMarkup(btn.dataset.piece, player_color);
    });

    const layer = document.getElementById('clash-pieces-layer');
    layer.innerHTML = '';
    clashPieceNodes.clear();
    clashTargetNodes.clear();

    resizeClashCanvas();
    resizeClashEnergyCanvas();
    clashLastFrameTime = performance.now();
    if (!clashAnimFrameId) {
        clashAnimFrameId = requestAnimationFrame(clashRenderLoop);
    }
}

function exitClashMode() {
    clashModeActive = false;
    if (clashAnimFrameId) {
        cancelAnimationFrame(clashAnimFrameId);
        clashAnimFrameId = null;
    }
    clashSnapshot = null;
    clashPieceNodes.clear();
    clashTargetNodes.clear();
    clashEnergySegNodes = [];
    clashEnergyLastWhole = null;
    clashEnergySparks = [];
    clashHoveredSquare = null;
    clashHoverPreviewKey = '';
    clashParticles = [];
    clashShockwaves = [];
    seenClashEventIds.clear();
    selectedClashDeckPiece = null;
    selectedClashPieceId = null;
    clashDragState = null;

    document.getElementById('app-container').classList.remove('clash-mode');
    document.getElementById('clash-hud').classList.add('hidden');
    document.getElementById('clash-pieces-layer').classList.add('hidden');
    document.getElementById('clash-pieces-layer').innerHTML = '';
    document.getElementById('clash-hover-layer').classList.add('hidden');
    document.getElementById('clash-hover-preview').classList.add('hidden');
    document.getElementById('clash-fx-canvas').classList.add('hidden');
    document.getElementById('clash-promotion-bar').classList.add('hidden');
    document.getElementById('clash-controls-panel').classList.add('hidden');
    document.getElementById('clash-drag-ghost').classList.add('hidden');
}

function resizeClashEnergyCanvas() {
    const canvas = document.getElementById('clash-energy-fx-canvas');
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
        const w = Math.round(rect.width);
        const h = Math.round(rect.height);
        if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
        }
    }
}

function resizeClashCanvas() {
    const canvas = document.getElementById('clash-fx-canvas');
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
        if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
            canvas.width = Math.round(rect.width);
            canvas.height = Math.round(rect.height);
        }
    }
}

function formatClashClock(seconds) {
    const clamped = Math.max(0, Math.ceil(seconds));
    const mins = Math.floor(clamped / 60);
    const secs = clamped % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function getLiveClashEnergy() {
    if (!clashSnapshot) return 0;
    if (!clashSnapshot.started || !current_state || current_state.status !== 'playing') {
        return clashSnapshot.my_energy;
    }
    const dtSec = Math.min(Math.max(0, (performance.now() - clashSnapshotTime) / 1000), 0.08);
    const rate = CLASH_ENERGY_RATES[clashSnapshot.energy_multiplier] || CLASH_ENERGY_RATES[1];
    return Math.min(clashSnapshot.max_energy, clashSnapshot.my_energy + rate * dtSec);
}

function handleClashStateUpdate(state) {
    if (!clashModeActive) {
        enterClashMode();
    } else if (clashSnapshot && state.clash && state.clash.tick < clashSnapshot.tick) {
        seenClashEventIds.clear();
        clashParticles = [];
        clashShockwaves = [];
        clashEnergyLastWhole = null;
        clashEnergySparks = [];
        clashCardWasAffordable = { p: null, n: null, b: null, r: null, q: null };
        selectedClashDeckPiece = null;
        selectedClashPieceId = null;
    }
    clashSnapshot = state.clash;
    clashSnapshotTime = performance.now();

    // Trigger canvas particle bursts & board shake for new server events.
    if (Array.isArray(clashSnapshot.events)) {
        for (const ev of clashSnapshot.events) {
            if (!seenClashEventIds.has(ev.id)) {
                seenClashEventIds.add(ev.id);
                triggerClashEventFX(ev);
            }
        }
        if (seenClashEventIds.size > 400) {
            const activeIds = new Set(clashSnapshot.events.map(e => e.id));
            seenClashEventIds = activeIds;
        }
    }

    // Update HUD: timer, multiplier, material scores.
    document.getElementById('clash-timer').innerText = formatClashClock(clashSnapshot.time_remaining);
    const mult = clashSnapshot.energy_multiplier || 1;
    const multBadge = document.getElementById('clash-multiplier-badge');
    multBadge.innerText = `×${mult}`;
    multBadge.className = `mult-${mult}`;

    const energyBar = document.getElementById('clash-energy-bar');
    energyBar.className = `mult-${mult}`;
    document.getElementById('clash-energy-rate-label').innerText = CLASH_RATE_LABELS[mult] || CLASH_RATE_LABELS[1];

    document.getElementById('clash-score-white').innerText = clashSnapshot.scores ? clashSnapshot.scores.white : 0;
    document.getElementById('clash-score-black').innerText = clashSnapshot.scores ? clashSnapshot.scores.black : 0;

    // Non-blocking free promotion bar.
    const promoBar = document.getElementById('clash-promotion-bar');
    if (state.status === 'playing' && clashSnapshot.pending_promotions && clashSnapshot.pending_promotions.length > 0) {
        promoBar.classList.remove('hidden');
    } else {
        promoBar.classList.add('hidden');
    }

    // Status & game-over messages.
    const goEl = document.getElementById('game-over-message');
    const statusEl = document.getElementById('status-message');
    if (state.status === 'game_over') {
        selectedClashDeckPiece = null;
        selectedClashPieceId = null;
        goEl.classList.remove('hidden');
        const winnerLabel = state.winner === 'white' ? 'BLANCS' : (state.winner === 'black' ? 'NOIRS' : 'ÉGALITÉ');
        const wPts = clashSnapshot.scores ? clashSnapshot.scores.white : 0;
        const bPts = clashSnapshot.scores ? clashSnapshot.scores.black : 0;
        if (clashSnapshot.win_reason === 'double_king_capture') {
            goEl.innerText = "Égalité ! Les deux Rois ont été détruits sur le même tick !";
        } else if (clashSnapshot.win_reason === 'king_captured') {
            goEl.innerText = `Victoire des ${winnerLabel} — Roi adverse détruit !`;
        } else if (clashSnapshot.win_reason === 'timeout_material') {
            goEl.innerText = `Fin du chrono (5:00) — Victoire aux points (${wPts} vs ${bPts}) : ${winnerLabel} !`;
        } else if (clashSnapshot.win_reason === 'timeout_draw') {
            goEl.innerText = `Fin du chrono (5:00) — Égalité parfaite aux points (${wPts} - ${bPts}) !`;
        } else if (clashSnapshot.win_reason === 'resign') {
            goEl.innerText = `Victoire des ${winnerLabel} par abandon !`;
        } else {
            goEl.innerText = state.winner === 'draw' ? "Match Nul !" : `Victoire des ${winnerLabel} !`;
        }
        statusEl.innerText = "Partie terminée";
    } else {
        goEl.classList.add('hidden');
        if (!clashSnapshot.started) {
            statusEl.innerText = state.is_bot_game
                ? "Préparez-vous — Combat contre le Bot Amateur !"
                : "En attente du second joueur...";
        } else if (selectedClashDeckPiece) {
            statusEl.innerText = "Cliquez une case vide dans votre moitié de terrain";
        } else {
            statusEl.innerText = "Temps réel — Invoquez et déplacez librement !";
        }
    }

    // Validate currently selected board piece.
    if (selectedClashPieceId) {
        const sel = clashSnapshot.pieces.find(p => p.id === selectedClashPieceId);
        if (!sel || sel.state !== 'ACTIVE' || sel.color !== player_color) {
            selectedClashPieceId = null;
        }
    }

    refreshClashBoardHighlights();
}

function triggerClashShake() {
    const container = document.getElementById('board-container');
    container.classList.remove('board-shake');
    void container.offsetWidth;
    container.classList.add('board-shake');
}

function spawnBurst(bx, by, colorHex, count, speed = 2.6) {
    for (let i = 0; i < count; i++) {
        const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
        const spd = speed * (0.45 + Math.random() * 0.85);
        clashParticles.push({
            bx,
            by,
            vx: Math.cos(angle) * spd,
            vy: Math.sin(angle) * spd,
            life: 0,
            maxLife: 0.35 + Math.random() * 0.25,
            size: 2.5 + Math.random() * 3.5,
            color: colorHex
        });
    }
}

function triggerClashEventFX(ev) {
    if (ev.kind === 'spawn') {
        const bx = ev.col + 0.5;
        const by = ev.row + 0.5;
        const color = ev.color === 'white' ? '#38bdf8' : '#a855f7';
        spawnBurst(bx, by, color, 14, 2.2);
        clashShockwaves.push({ bx, by, life: 0, maxLife: 0.38, maxRadius: 0.65, color });
    } else if (ev.kind === 'collision') {
        const bx = ev.x + 0.5;
        const by = ev.y + 0.5;
        triggerClashShake();
        SoundEngine.playClashCapture();
        if (ev.outcome === 'king_captured') {
            spawnBurst(bx, by, '#facc15', 30, 4.2);
            spawnBurst(bx, by, '#f43f5e', 20, 3.0);
            clashShockwaves.push({ bx, by, life: 0, maxLife: 0.55, maxRadius: 1.4, color: '#facc15' });
        } else if (ev.outcome === 'mutual') {
            spawnBurst(bx, by, '#f43f5e', 22, 3.4);
            spawnBurst(bx, by, '#38bdf8', 14, 2.6);
            clashShockwaves.push({ bx, by, life: 0, maxLife: 0.42, maxRadius: 0.95, color: '#f43f5e' });
        } else {
            const color = ev.winner_color === 'white' ? '#38bdf8' : '#c084fc';
            spawnBurst(bx, by, color, 18, 3.0);
            clashShockwaves.push({ bx, by, life: 0, maxLife: 0.36, maxRadius: 0.8, color });
        }
    } else if (ev.kind === 'promote') {
        const bx = ev.col + 0.5;
        const by = ev.row + 0.5;
        SoundEngine.playClashPromote();
        spawnBurst(bx, by, '#facc15', 22, 3.1);
        clashShockwaves.push({ bx, by, life: 0, maxLife: 0.45, maxRadius: 0.9, color: '#facc15' });
    }
}

function isInOwnSpawnHalf(row) {
    if (player_color === 'white') return row >= 4 && row <= 7;
    if (player_color === 'black') return row >= 0 && row <= 3;
    return false;
}

function isClashSquareEmptyForSpawn(row, col) {
    if (!clashSnapshot) return false;
    for (const p of clashSnapshot.pieces) {
        if (p.state !== 'MOVING') {
            if (p.row === row && p.col === col) return false;
        } else {
            if (p.color === player_color && p.target && p.target[0] === row && p.target[1] === col) {
                return false;
            }
            if (!p.is_airborne) {
                if (Math.hypot(p.x - col, p.y - row) <= 0.45) return false;
                if (Math.round(p.x) === col && Math.round(p.y) === row) return false;
            }
        }
    }
    return true;
}

function getClientClashLegalTargets(piece) {
    if (!piece || !clashSnapshot || piece.state !== 'ACTIVE') return [];
    const sr = piece.row;
    const sc = piece.col;
    const color = piece.color;
    const pType = piece.type;
    const targets = [];

    const hasStationaryFriendly = (r, c) => {
        for (const other of clashSnapshot.pieces) {
            if (other.id !== piece.id && other.color === color && other.state !== 'MOVING' && other.row === r && other.col === c) {
                return true;
            }
        }
        return false;
    };

    const hasFriendlyBlock = (r, c) => {
        for (const other of clashSnapshot.pieces) {
            if (other.id === piece.id || other.color !== color) continue;
            if (other.state !== 'MOVING') {
                if (other.row === r && other.col === c) return true;
            } else if (other.target && other.target[0] === r && other.target[1] === c) {
                return true;
            }
        }
        return false;
    };

    const hasStationaryEnemy = (r, c) => {
        for (const other of clashSnapshot.pieces) {
            if (other.color !== color && other.state !== 'MOVING' && other.row === r && other.col === c) {
                return true;
            }
        }
        return false;
    };

    const hasGroundedEnemyAt = (r, c) => {
        for (const other of clashSnapshot.pieces) {
            if (other.color === color || other.is_airborne) continue;
            if (other.state !== 'MOVING') {
                if (other.row === r && other.col === c) return true;
            } else if (Math.abs(other.x - c) <= 0.55 && Math.abs(other.y - r) <= 0.55) {
                return true;
            }
        }
        return false;
    };

    if (pType === 'k') {
        for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
                if (dr === 0 && dc === 0) continue;
                const nr = sr + dr;
                const nc = sc + dc;
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && !hasFriendlyBlock(nr, nc)) {
                    targets.push({ row: nr, col: nc, isCapture: hasGroundedEnemyAt(nr, nc) });
                }
            }
        }
        return targets;
    }

    if (pType === 'n') {
        const jumps = [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]];
        for (const [dr, dc] of jumps) {
            const nr = sr + dr;
            const nc = sc + dc;
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && !hasFriendlyBlock(nr, nc)) {
                targets.push({ row: nr, col: nc, isCapture: hasGroundedEnemyAt(nr, nc) });
            }
        }
        return targets;
    }

    if (pType === 'r' || pType === 'b' || pType === 'q') {
        const dirs = [];
        if (pType === 'r' || pType === 'q') dirs.push([-1,0],[1,0],[0,-1],[0,1]);
        if (pType === 'b' || pType === 'q') dirs.push([-1,-1],[-1,1],[1,-1],[1,1]);
        for (const [dr, dc] of dirs) {
            for (let step = 1; step < 8; step++) {
                const nr = sr + dr * step;
                const nc = sc + dc * step;
                if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) break;
                if (hasStationaryFriendly(nr, nc)) break;
                const enemyStop = hasStationaryEnemy(nr, nc);
                if (!hasFriendlyBlock(nr, nc)) {
                    targets.push({ row: nr, col: nc, isCapture: enemyStop || hasGroundedEnemyAt(nr, nc) });
                }
                if (enemyStop) break;
            }
        }
        return targets;
    }

    if (pType === 'p') {
        const forward = color === 'white' ? -1 : 1;
        const startRow = color === 'white' ? 6 : 1;
        const r1 = sr + forward;
        if (r1 >= 0 && r1 < 8) {
            if (!hasStationaryEnemy(r1, sc) && !hasFriendlyBlock(r1, sc)) {
                targets.push({ row: r1, col: sc, isCapture: false });
            }
            if (sr === startRow) {
                const r2 = sr + 2 * forward;
                if (
                    r2 >= 0 && r2 < 8 &&
                    !hasStationaryEnemy(r1, sc) &&
                    !hasStationaryFriendly(r1, sc) &&
                    !hasStationaryEnemy(r2, sc) &&
                    !hasFriendlyBlock(r2, sc)
                ) {
                    targets.push({ row: r2, col: sc, isCapture: false });
                }
            }
            for (const dc of [-1, 1]) {
                const nc = sc + dc;
                if (nc >= 0 && nc < 8 && !hasFriendlyBlock(r1, nc) && hasGroundedEnemyAt(r1, nc)) {
                    targets.push({ row: r1, col: nc, isCapture: true });
                }
            }
        }
    }
    return targets;
}

function updateClashHoverPreview() {
    if (!clashModeActive || !clashBoardCells.length) return;
    if (!(clashDragState && clashDragState.dragging)) {
        for (let r = 0; r < 8; r++) {
            for (let c = 0; c < 8; c++) {
                clashBoardCells[r][c].classList.remove('clash-drop-hover');
            }
        }
    }

    const previewEl = document.getElementById('clash-hover-preview');
    if (!previewEl) return;

    if (
        selectedClashDeckPiece &&
        !(clashDragState && clashDragState.dragging) &&
        clashHoveredSquare &&
        clashSnapshot &&
        clashSnapshot.started &&
        current_state &&
        current_state.status === 'playing'
    ) {
        const { row, col } = clashHoveredSquare;
        const cost = CLASH_SPAWN_COSTS[selectedClashDeckPiece] || 99;
        if (
            isInOwnSpawnHalf(row) &&
            isClashSquareEmptyForSpawn(row, col) &&
            getLiveClashEnergy() + 1e-6 >= cost
        ) {
            const key = `${player_color}_${selectedClashDeckPiece}`;
            if (clashHoverPreviewKey !== key) {
                previewEl.innerHTML = getPieceSvgMarkup(selectedClashDeckPiece, player_color);
                clashHoverPreviewKey = key;
            }
            const isReversed = player_color === 'black';
            const vx = isReversed ? 7 - col : col;
            const vy = isReversed ? 7 - row : row;
            previewEl.style.transform = `translate3d(${vx * 100}%, ${vy * 100}%, 0)`;
            previewEl.classList.remove('hidden');
            if (clashBoardCells[row] && clashBoardCells[row][col]) {
                clashBoardCells[row][col].classList.add('clash-drop-hover');
            }
            return;
        }
    }

    previewEl.classList.add('hidden');
}

function refreshClashBoardHighlights() {
    if (!clashModeActive || !clashBoardCells.length) return;
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const td = clashBoardCells[r][c];
            td.classList.remove('selected', 'highlight-move', 'highlight-capture', 'clash-spawn-zone', 'clash-spawn-valid');
        }
    }

    if (!clashSnapshot || !current_state || current_state.status !== 'playing' || !clashSnapshot.started) {
        updateClashHoverPreview();
        return;
    }

    const showSpawn = selectedClashDeckPiece || (clashDragState && clashDragState.dragging);
    if (showSpawn) {
        for (let r = 0; r < 8; r++) {
            if (!isInOwnSpawnHalf(r)) continue;
            for (let c = 0; c < 8; c++) {
                const td = clashBoardCells[r][c];
                td.classList.add('clash-spawn-zone');
                if (isClashSquareEmptyForSpawn(r, c)) {
                    td.classList.add('clash-spawn-valid');
                }
            }
        }
        updateClashHoverPreview();
        return;
    }

    if (selectedClashPieceId) {
        const piece = clashSnapshot.pieces.find(p => p.id === selectedClashPieceId);
        if (piece && piece.state === 'ACTIVE') {
            clashBoardCells[piece.row][piece.col].classList.add('selected');
            const targets = getClientClashLegalTargets(piece);
            for (const t of targets) {
                clashBoardCells[t.row][t.col].classList.add(t.isCapture ? 'highlight-capture' : 'highlight-move');
            }
        }
    }
    updateClashHoverPreview();
}

function createClashPieceNode(p) {
    const root = document.createElement('div');
    root.className = 'clash-piece';

    const shadow = document.createElement('div');
    shadow.className = 'clash-jump-shadow';

    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('class', 'clash-ring');
    svg.setAttribute('viewBox', '0 0 100 100');

    const bgCircle = document.createElementNS(svgNS, 'circle');
    bgCircle.setAttribute('class', 'clash-ring-bg');
    bgCircle.setAttribute('cx', '50');
    bgCircle.setAttribute('cy', '50');
    bgCircle.setAttribute('r', '42');

    const fgCircle = document.createElementNS(svgNS, 'circle');
    fgCircle.setAttribute('class', 'clash-ring-fg');
    fgCircle.setAttribute('cx', '50');
    fgCircle.setAttribute('cy', '50');
    fgCircle.setAttribute('r', '42');
    fgCircle.style.strokeDasharray = `${CLASH_RING_CIRCUMFERENCE}`;

    svg.appendChild(bgCircle);
    svg.appendChild(fgCircle);

    const glyph = document.createElement('span');
    glyph.className = 'clash-piece-glyph';
    const pieceKey = `${p.color}_${p.type}`;
    glyph.innerHTML = getPieceSvgMarkup(p.type, p.color);

    const timerBadge = document.createElement('span');
    timerBadge.className = 'clash-timer-badge hidden';

    root.appendChild(shadow);
    root.appendChild(svg);
    root.appendChild(glyph);
    root.appendChild(timerBadge);

    document.getElementById('clash-pieces-layer').appendChild(root);
    return { root, shadow, svg, fgCircle, glyph, timerBadge, pieceKey };
}

function spawnEnergyImpactSparks(segIndex, mult) {
    const canvas = document.getElementById('clash-energy-fx-canvas');
    if (!canvas || canvas.width === 0 || canvas.height === 0) return;
    const padX = 8;
    const usableW = Math.max(1, canvas.width - padX * 2);
    const x = padX + ((segIndex + 0.92) / 20) * usableW;
    const y = canvas.height * 0.5;
    const count = mult >= 3 ? 16 : (mult === 2 ? 12 : 8);
    const palette = mult >= 3
        ? ['#ffffff', '#fef08a', '#f59e0b', '#fb7185']
        : (mult === 2 ? ['#ffffff', '#fef08a', '#e879f9', '#38bdf8'] : ['#ffffff', '#fef08a', '#7dd3fc']);

    for (let i = 0; i < count; i++) {
        const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.5;
        const speed = (28 + Math.random() * 54) * (1 + (mult - 1) * 0.25);
        clashEnergySparks.push({
            x,
            y,
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed,
            life: 0,
            maxLife: 0.22 + Math.random() * 0.16,
            size: 1.5 + Math.random() * 2.2,
            color: palette[i % palette.length]
        });
    }
}

function drawElectricArc(ctx, x1, y1, x2, y2, jitter, color, lineWidth) {
    const segments = 5;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    for (let i = 1; i < segments; i++) {
        const t = i / segments;
        const px = x1 + (x2 - x1) * t + (Math.random() - 0.5) * jitter;
        const py = y1 + (y2 - y1) * t + (Math.random() - 0.5) * jitter;
        ctx.lineTo(px, py);
    }
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
}

function renderClashEnergyFx(dt, liveEnergy, maxEnergy, mult, isPrecharging, isPlaying) {
    resizeClashEnergyCanvas();
    const canvas = document.getElementById('clash-energy-fx-canvas');
    if (!canvas || canvas.width === 0 || canvas.height === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const padX = 8;
    const padY = 10;
    const usableW = Math.max(1, canvas.width - padX * 2);
    const barTop = padY;
    const barBottom = canvas.height - padY;
    const barMid = canvas.height * 0.5;
    const edgeX = padX + (liveEnergy / maxEnergy) * usableW;

    // 1. Pre-charge static electricity arcs crackling on the charging leading edge (0.2s-0.3s before +1).
    if (isPlaying && liveEnergy < maxEnergy) {
        const showAmbientOverdrive = mult >= 2 && Math.random() < (mult === 3 ? 0.65 : 0.35);
        if (isPrecharging || showAmbientOverdrive) {
            const arcCount = isPrecharging
                ? (mult >= 3 ? 6 : (mult === 2 ? 4 : 2))
                : (mult >= 3 ? 3 : 1);
            const jitter = isPrecharging ? (5 + mult * 2.5) : (3 + mult * 1.5);
            const mainColor = mult >= 3 ? '#fef08a' : (mult === 2 ? '#e879f9' : '#7dd3fc');
            const coreColor = '#ffffff';

            for (let i = 0; i < arcCount; i++) {
                const startY = barTop + Math.random() * (barBottom - barTop);
                const endX = edgeX + (Math.random() - 0.3) * (10 + mult * 4);
                const endY = barTop - 3 + Math.random() * (barBottom - barTop + 6);
                drawElectricArc(ctx, edgeX, startY, endX, endY, jitter, mainColor, 1.8 + mult * 0.2);
                if (isPrecharging && i % 2 === 0) {
                    drawElectricArc(ctx, edgeX, startY, endX, endY, jitter * 0.6, coreColor, 0.9);
                }
            }

            // Emit tiny crackling micro-sparks on the leading edge during pre-charge.
            if (isPrecharging && Math.random() < 0.45 * mult) {
                clashEnergySparks.push({
                    x: edgeX,
                    y: barMid + (Math.random() - 0.5) * (barBottom - barTop),
                    vx: (Math.random() - 0.3) * 35,
                    vy: (Math.random() - 0.5) * 45,
                    life: 0,
                    maxLife: 0.14 + Math.random() * 0.1,
                    size: 1.2 + Math.random() * 1.4,
                    color: mult >= 3 ? '#fef08a' : '#e0f2fe'
                });
            }
        }
    }

    // 2. Render & advance impact / static sparks.
    for (let i = clashEnergySparks.length - 1; i >= 0; i--) {
        const sp = clashEnergySparks[i];
        sp.life += dt;
        if (sp.life >= sp.maxLife) {
            clashEnergySparks.splice(i, 1);
            continue;
        }
        sp.x += sp.vx * dt;
        sp.y += sp.vy * dt;
        const alpha = 1 - sp.life / sp.maxLife;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = sp.color;
        ctx.shadowColor = sp.color;
        ctx.shadowBlur = 6;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, sp.size * (0.4 + 0.6 * alpha), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }
}

function clashRenderLoop(now) {
    if (!clashModeActive) return;

    const frameDt = Math.min(Math.max(0, (now - clashLastFrameTime) / 1000), 0.05);
    clashLastFrameTime = now;

    if (clashSnapshot) {
        const isPlaying = current_state && current_state.status === 'playing' && clashSnapshot.started;
        const dtSec = isPlaying ? Math.min(Math.max(0, (now - clashSnapshotTime) / 1000), 0.08) : 0;

        // 1. Smooth 20-segment energy bar, pre-charge static electricity & +1 impact pop.
        const mult = clashSnapshot.energy_multiplier || 1;
        const rate = CLASH_ENERGY_RATES[mult] || CLASH_ENERGY_RATES[1];
        const maxEnergy = clashSnapshot.max_energy || 20;
        const liveEnergy = Math.min(
            maxEnergy,
            clashSnapshot.my_energy + (isPlaying ? rate * dtSec : 0)
        );
        const wholeEnergy = Math.floor(liveEnergy + 1e-6);
        const fracEnergy = Math.max(0, Math.min(1, liveEnergy - wholeEnergy));

        if (clashEnergyLastWhole === null) {
            clashEnergyLastWhole = wholeEnergy;
        } else if (isPlaying && wholeEnergy > clashEnergyLastWhole) {
            for (let idx = clashEnergyLastWhole; idx < Math.min(20, wholeEnergy); idx++) {
                const segNode = clashEnergySegNodes[idx];
                if (segNode) {
                    segNode.seg.classList.remove('seg-impact-pop');
                    void segNode.seg.offsetWidth;
                    segNode.seg.classList.add('seg-impact-pop');
                }
                spawnEnergyImpactSparks(idx, mult);
            }
            clashEnergyLastWhole = wholeEnergy;
        } else if (wholeEnergy < clashEnergyLastWhole) {
            clashEnergyLastWhole = wholeEnergy;
        }

        const timeToNextUnit = (isPlaying && liveEnergy < maxEnergy - 1e-6)
            ? ((1.0 - fracEnergy) / rate)
            : Infinity;
        const isPrecharging = timeToNextUnit <= CLASH_PRECHARGE_WINDOW_SEC;

        for (let i = 0; i < clashEnergySegNodes.length; i++) {
            const { seg, fill } = clashEnergySegNodes[i];
            if (i < wholeEnergy) {
                fill.style.width = '100%';
                seg.classList.add('seg-filled');
                seg.classList.remove('seg-charging', 'seg-precharge');
            } else if (i === wholeEnergy && liveEnergy < maxEnergy) {
                fill.style.width = `${fracEnergy * 100}%`;
                seg.classList.remove('seg-filled');
                seg.classList.add('seg-charging');
                seg.classList.toggle('seg-precharge', isPrecharging);
            } else {
                fill.style.width = '0%';
                seg.classList.remove('seg-filled', 'seg-charging', 'seg-precharge');
            }
        }

        document.getElementById('clash-energy-label').innerText = `ÉNERGIE : ${wholeEnergy} / ${maxEnergy}`;
        renderClashEnergyFx(frameDt, liveEnergy, maxEnergy, mult, isPrecharging, isPlaying);

        // 2. Deck card affordability, unlock glow pulse & auto-cancel if energy drops below selected cost.
        document.querySelectorAll('.clash-deck-card').forEach(card => {
            const pType = card.dataset.piece;
            const cost = CLASH_SPAWN_COSTS[pType] || 99;
            const affordable = isPlaying && liveEnergy + 1e-6 >= cost;
            if (clashCardWasAffordable[pType] === false && affordable) {
                card.classList.remove('card-unlock-pulse');
                void card.offsetWidth;
                card.classList.add('card-unlock-pulse');
            }
            clashCardWasAffordable[pType] = affordable;
            card.classList.toggle('unaffordable', !affordable);
            card.classList.toggle('selected', selectedClashDeckPiece === pType);
        });

        if (selectedClashDeckPiece && isPlaying) {
            const selCost = CLASH_SPAWN_COSTS[selectedClashDeckPiece] || 99;
            if (liveEnergy + 1e-6 < selCost) {
                selectedClashDeckPiece = null;
                refreshClashBoardHighlights();
            }
        }

        // 3. Smoothly extrapolate and render all active pieces + own moving targets.
        const layer = document.getElementById('clash-pieces-layer');
        const isReversed = player_color === 'black';
        const seenPieces = new Set();
        const seenTargets = new Set();

        for (const p of clashSnapshot.pieces) {
            seenPieces.add(p.id);
            let node = clashPieceNodes.get(p.id);
            if (!node) {
                node = createClashPieceNode(p);
                clashPieceNodes.set(p.id, node);
            }

            const expectedKey = `${p.color}_${p.type}`;
            if (node.pieceKey !== expectedKey) {
                node.pieceKey = expectedKey;
                node.glyph.innerHTML = getPieceSvgMarkup(p.type, p.color);
            }

            let ex = Math.max(0, Math.min(7, p.x + p.vx * dtSec));
            let ey = Math.max(0, Math.min(7, p.y + p.vy * dtSec));
            if (isReversed) {
                ex = 7 - ex;
                ey = 7 - ey;
            }
            node.root.style.transform = `translate3d(${ex * 100}%, ${ey * 100}%, 0)`;

            node.root.className = `clash-piece piece-${p.color} state-${p.state.toLowerCase()}` +
                (p.id === selectedClashPieceId ? ' is-selected' : '');

            if ((p.state === 'ACTIVATING' || p.state === 'COOLDOWN') && p.state_duration > 0) {
                const rem = Math.max(0, p.state_timer - dtSec);
                const frac = Math.max(0, Math.min(1, rem / p.state_duration));
                node.svg.style.display = 'block';
                node.fgCircle.style.strokeDashoffset = `${CLASH_RING_CIRCUMFERENCE * (1 - frac)}`;
                node.timerBadge.innerText = `${rem.toFixed(1)}s`;
                node.timerBadge.classList.remove('hidden');
            } else {
                node.svg.style.display = 'none';
                node.timerBadge.classList.add('hidden');
            }

            if (p.is_airborne) {
                const liftPx = p.jump_height * 18;
                const scale = 1 + p.jump_height * 0.25;
                node.glyph.style.transform = `translateY(${-liftPx}px) scale(${scale})`;
                node.shadow.style.opacity = `${0.25 + p.jump_height * 0.55}`;
                node.root.style.zIndex = '12';
            } else {
                node.glyph.style.transform = '';
                node.shadow.style.opacity = '0';
                node.root.style.zIndex = '4';
            }

            // Target reticle ONLY for player's own moving pieces (never opponent's).
            if (p.color === player_color && p.target && p.state === 'MOVING') {
                seenTargets.add(p.id);
                let targetEl = clashTargetNodes.get(p.id);
                if (!targetEl) {
                    targetEl = document.createElement('div');
                    targetEl.className = 'clash-piece';
                    const reticle = document.createElement('div');
                    reticle.className = 'clash-own-target';
                    targetEl.appendChild(reticle);
                    layer.appendChild(targetEl);
                    clashTargetNodes.set(p.id, targetEl);
                }
                const tx = isReversed ? 7 - p.target[1] : p.target[1];
                const ty = isReversed ? 7 - p.target[0] : p.target[0];
                targetEl.style.transform = `translate3d(${tx * 100}%, ${ty * 100}%, 0)`;
            }
        }

        for (const [pid, node] of clashPieceNodes.entries()) {
            if (!seenPieces.has(pid)) {
                node.root.remove();
                clashPieceNodes.delete(pid);
            }
        }
        for (const [pid, targetEl] of clashTargetNodes.entries()) {
            if (!seenTargets.has(pid)) {
                targetEl.remove();
                clashTargetNodes.delete(pid);
            }
        }
    }

    renderClashFx(frameDt);
    clashAnimFrameId = requestAnimationFrame(clashRenderLoop);
}

function renderClashFx(dt) {
    resizeClashCanvas();
    const canvas = document.getElementById('clash-fx-canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx || canvas.width === 0 || canvas.height === 0) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const isReversed = player_color === 'black';
    const sqW = canvas.width / 8;
    const sqH = canvas.height / 8;

    for (let i = clashShockwaves.length - 1; i >= 0; i--) {
        const sw = clashShockwaves[i];
        sw.life += dt;
        if (sw.life >= sw.maxLife) {
            clashShockwaves.splice(i, 1);
            continue;
        }
        const t = sw.life / sw.maxLife;
        const cx = (isReversed ? 8 - sw.bx : sw.bx) * sqW;
        const cy = (isReversed ? 8 - sw.by : sw.by) * sqH;
        const radius = sw.maxRadius * sqW * t;
        ctx.save();
        ctx.globalAlpha = 1 - t;
        ctx.strokeStyle = sw.color;
        ctx.lineWidth = 3 * (1 - t) + 1;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
    }

    for (let i = clashParticles.length - 1; i >= 0; i--) {
        const pt = clashParticles[i];
        pt.life += dt;
        if (pt.life >= pt.maxLife) {
            clashParticles.splice(i, 1);
            continue;
        }
        pt.bx += pt.vx * dt;
        pt.by += pt.vy * dt;
        const alpha = 1 - pt.life / pt.maxLife;
        const px = (isReversed ? 8 - pt.bx : pt.bx) * sqW;
        const py = (isReversed ? 8 - pt.by : pt.by) * sqH;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = pt.color;
        ctx.beginPath();
        ctx.arc(px, py, pt.size * (0.4 + 0.6 * alpha), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }
}

function clearClashDropHover() {
    if (clashDragState && clashDragState.hoveredCell) {
        clashDragState.hoveredCell.classList.remove('clash-drop-hover');
        clashDragState.hoveredCell = null;
    }
}

function getBoardSquareFromPoint(clientX, clientY) {
    const el = document.elementFromPoint(clientX, clientY);
    if (!el) return null;
    const td = el.closest('#chessboard td[data-r]');
    if (!td) return null;
    return {
        td,
        row: parseInt(td.dataset.r, 10),
        col: parseInt(td.dataset.c, 10)
    };
}

function onClashDeckPointerDown(e) {
    if (!clashModeActive || !clashSnapshot || !clashSnapshot.started || !current_state || current_state.status !== 'playing') {
        return;
    }
    const card = e.currentTarget;
    const pieceType = card.dataset.piece;
    const cost = CLASH_SPAWN_COSTS[pieceType] || 99;
    if (getLiveClashEnergy() + 1e-6 < cost) {
        return;
    }
    e.preventDefault();
    clashDragState = {
        pieceType,
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        dragging: false,
        hoveredCell: null
    };
}

function onClashDeckPointerMove(e) {
    if (!clashDragState || e.pointerId !== clashDragState.pointerId) return;
    const dist = Math.hypot(e.clientX - clashDragState.startX, e.clientY - clashDragState.startY);
    const ghost = document.getElementById('clash-drag-ghost');

    if (!clashDragState.dragging && dist > 8) {
        clashDragState.dragging = true;
        selectedClashDeckPiece = clashDragState.pieceType;
        selectedClashPieceId = null;
        ghost.innerHTML = getPieceSvgMarkup(clashDragState.pieceType, player_color);
        ghost.classList.remove('hidden');
        refreshClashBoardHighlights();
    }

    if (clashDragState.dragging) {
        ghost.style.left = `${e.clientX}px`;
        ghost.style.top = `${e.clientY}px`;

        clearClashDropHover();
        const hit = getBoardSquareFromPoint(e.clientX, e.clientY);
        if (hit && isInOwnSpawnHalf(hit.row) && isClashSquareEmptyForSpawn(hit.row, hit.col)) {
            hit.td.classList.add('clash-drop-hover');
            clashDragState.hoveredCell = hit.td;
        }
    }
}

function onClashDeckPointerUp(e) {
    if (!clashDragState || e.pointerId !== clashDragState.pointerId) return;
    const state = clashDragState;
    clashDragState = null;

    const ghost = document.getElementById('clash-drag-ghost');
    ghost.classList.add('hidden');
    if (state.hoveredCell) state.hoveredCell.classList.remove('clash-drop-hover');

    if (state.dragging) {
        const hit = getBoardSquareFromPoint(e.clientX, e.clientY);
        if (hit && isInOwnSpawnHalf(hit.row) && isClashSquareEmptyForSpawn(hit.row, hit.col)) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({
                    type: 'clash_spawn',
                    piece: state.pieceType,
                    row: hit.row,
                    col: hit.col
                }));
            }
        }
        selectedClashDeckPiece = null;
    } else {
        // Simple click/tap: toggle deck card selection for click-to-spawn.
        selectedClashPieceId = null;
        selectedClashDeckPiece = (selectedClashDeckPiece === state.pieceType) ? null : state.pieceType;
        const statusEl = document.getElementById('status-message');
        if (selectedClashDeckPiece) {
            statusEl.innerText = "Cliquez une case vide dans votre moitié de terrain";
        } else if (clashSnapshot && clashSnapshot.started) {
            statusEl.innerText = "Temps réel — Invoquez et déplacez librement !";
        }
    }
    refreshClashBoardHighlights();
}

function onClashDeckPointerCancel(e) {
    if (!clashDragState || e.pointerId !== clashDragState.pointerId) return;
    document.getElementById('clash-drag-ghost').classList.add('hidden');
    clearClashDropHover();
    clashDragState = null;
    selectedClashDeckPiece = null;
    refreshClashBoardHighlights();
}

let clashRejectTimerId = null;

function handleClashActionRejected(msg) {
    console.warn('[ClashChess] Action refusée :', msg.action, msg.reason, msg.message);
    const statusEl = document.getElementById('status-message');
    if (!statusEl) return;
    if (clashRejectTimerId) {
        clearTimeout(clashRejectTimerId);
        clashRejectTimerId = null;
    }
    statusEl.innerText = msg.message || 'Action refusée.';
    statusEl.classList.remove('clash-status-reject');
    void statusEl.offsetWidth;
    statusEl.classList.add('clash-status-reject');
    clashRejectTimerId = setTimeout(() => {
        clashRejectTimerId = null;
        statusEl.classList.remove('clash-status-reject');
        if (clashModeActive && current_state && current_state.status === 'playing' && clashSnapshot && clashSnapshot.started) {
            statusEl.innerText = selectedClashDeckPiece
                ? 'Cliquez une case vide dans votre moitié de terrain'
                : 'Temps réel — Invoquez et déplacez librement !';
        }
    }, 1100);
}

function onClashSquareClick(e) {
    if (!clashModeActive || !clashSnapshot || !clashSnapshot.started || !current_state || current_state.status !== 'playing') {
        return;
    }

    const r = parseInt(e.currentTarget.dataset.r, 10);
    const c = parseInt(e.currentTarget.dataset.c, 10);

    // 1. Click-to-spawn when a deck card is selected.
    if (selectedClashDeckPiece) {
        const cost = CLASH_SPAWN_COSTS[selectedClashDeckPiece] || 99;
        if (isInOwnSpawnHalf(r) && isClashSquareEmptyForSpawn(r, c) && getLiveClashEnergy() + 1e-6 >= cost) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({
                    type: 'clash_spawn',
                    piece: selectedClashDeckPiece,
                    row: r,
                    col: c
                }));
            }
            selectedClashDeckPiece = null;
            refreshClashBoardHighlights();
            return;
        }
        selectedClashDeckPiece = null;
    }

    // 2. Execute move if a board piece is selected and destination is legal.
    if (selectedClashPieceId) {
        const selPiece = clashSnapshot.pieces.find(p => p.id === selectedClashPieceId);
        if (selPiece && selPiece.state === 'ACTIVE') {
            const targets = getClientClashLegalTargets(selPiece);
            const match = targets.find(t => t.row === r && t.col === c);
            if (match) {
                const moveCost = CLASH_MOVE_COSTS[selPiece.type] || 1;
                if (getLiveClashEnergy() + 1e-6 >= moveCost && ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({
                        type: 'clash_move',
                        piece_id: selPiece.id,
                        to: [r, c]
                    }));
                    SoundEngine.playClashMove();
                }
                selectedClashPieceId = null;
                refreshClashBoardHighlights();
                return;
            }
        }
    }

    // 3. Select/deselect own ACTIVE stationary piece on clicked square.
    const ownActive = clashSnapshot.pieces.find(
        p => p.color === player_color && p.state === 'ACTIVE' && p.row === r && p.col === c
    );
    if (ownActive) {
        selectedClashPieceId = (selectedClashPieceId === ownActive.id) ? null : ownActive.id;
    } else {
        selectedClashPieceId = null;
    }
    refreshClashBoardHighlights();
}
