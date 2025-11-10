# app.py — Simulador de Máquina de Turing (one-file)
# Ejecuta:
#   python app.py
# Luego abre: http://localhost:5000
# Requisitos:
#   python -m venv .venv
#   .venv\Scripts\activate   (Windows)  |  source .venv/bin/activate  (macOS/Linux)
#   pip install flask==3.0.0

from flask import Flask, request, jsonify, render_template_string
import re
from dataclasses import dataclass
from typing import Dict, Tuple, List

# =========================
# Núcleo: Máquina de Turing
# =========================

BLANK = '▁'  # símbolo de blanco visible

@dataclass
class Transition:
    write: str
    move: str  # 'L' | 'R' | 'S'
    next_state: str

class TuringMachine:
    def __init__(self, states, input_symbols, tape_symbols, transitions, start_state, accept_states, reject_states, blank=BLANK):
        self.states = set(states)
        self.input_symbols = set(input_symbols)
        self.tape_symbols = set(tape_symbols)
        self.transitions: Dict[Tuple[str, str], Transition] = {
            (s, r): Transition(*t) for (s, r), t in transitions.items()
        }
        self.start_state = start_state
        self.accept_states = set(accept_states)
        self.reject_states = set(reject_states)
        self.blank = blank
        self.reset()

    def reset(self):
        self.tape: List[str] = []
        self.head = 0
        self.current_state = self.start_state
        self.halted = False
        self.accepted = False

    def _ensure_cell(self, i: int):
        while i < 0:
            self.tape.insert(0, self.blank)
            self.head += 1
            i += 1
        while i >= len(self.tape):
            self.tape.append(self.blank)

    def _state_type(self, state: str) -> str:
        if state in self.accept_states:
            return "A"  # aceptación
        if state in self.reject_states:
            return "R"  # rechazo
        return "N"      # intermedio/normal

    def snapshot(self) -> dict:
        return {
            'estado': self.current_state,
            'cinta': ''.join(self.tape),
            'pos': self.head,
            'tipo': self._state_type(self.current_state),  # "A" | "R" | "N"
        }

    def step(self):
        if self.halted:
            return
        self._ensure_cell(self.head)
        symbol = self.tape[self.head]
        key = (self.current_state, symbol)
        if key not in self.transitions:
            # Sin transición: se detiene y decide por estado actual
            self.halted = True
            self.accepted = self.current_state in self.accept_states
            return
        t = self.transitions[key]
        # Escribir
        self.tape[self.head] = t.write
        # Mover
        if t.move == 'L':
            self.head -= 1
        elif t.move == 'R':
            self.head += 1
        # Cambiar estado
        self.current_state = t.next_state
        # Aceptar/Rechazar si aplica
        if self.current_state in self.accept_states:
            self.halted = True
            self.accepted = True
        elif self.current_state in self.reject_states:
            self.halted = True
            self.accepted = False

    def run(self, w: str, max_steps=10000):
        self.reset()
        self.tape = list(w) + [self.blank]
        self.head = 0
        self.current_state = self.start_state
        traza = [self.snapshot()]
        steps = 0
        while not self.halted and steps < max_steps:
            self.step()
            traza.append(self.snapshot())
            steps += 1
        return traza

# ============================================
# Definición de lenguajes (regex + DFA como MT)
# ============================================

def dfa_tm(states, alphabet, start, accepts, dfa_delta):
    """
    Construye una MT que simula un DFA moviendo solo a la derecha.
    En BLANK, si no hay transición definida, la máquina se detiene y acepta
    si el estado actual es de aceptación.
    """
    transitions = {}
    tape_symbols = set(alphabet) | {BLANK}
    for (q, a), q2 in dfa_delta.items():
        transitions[(q, a)] = (a, 'R', q2)
    return {
        'states': states,
        'input_symbols': alphabet,
        'tape_symbols': list(tape_symbols),
        'transitions': transitions,
        'start_state': start,
        'accept_states': accepts,
        'reject_states': [],   # puedes añadir explícitos si lo deseas
        'blank': BLANK
    }

REGEX_SUITE = {
    'regex_aorb_star_abb': r'(a|b)*abb',              # a)
    'regex_0s_1s':        r'0*1*',                    # b)
    'regex_ab_star':      r'(ab)*',                   # c)
    'regex_1_01_star_0':  r'1(?:01)*0',               # d)
    'regex_any_a_any':    r'(?:a|b)*a(?:a|b)*',       # e)
}

LANG_OPTIONS = [
    ('regex_aorb_star_abb', '(a|b)*abb'),
    ('regex_0s_1s',        '0*1*'),
    ('regex_ab_star',      '(ab)*'),
    ('regex_1_01_star_0',  '1(01)*0'),
    ('regex_any_a_any',    '(a+b)*a(a+b)*'),
]

PREBUILT_1 = dfa_tm(
    states=['q0','q1','q2','q3'],
    alphabet=['a','b'],
    start='q0',
    accepts=['q3'],
    dfa_delta={
        ('q0','a'):'q1', ('q0','b'):'q0',
        ('q1','a'):'q1', ('q1','b'):'q2',
        ('q2','a'):'q1', ('q2','b'):'q3',
        ('q3','a'):'q1', ('q3','b'):'q0',
    }
)
PREBUILT_2 = dfa_tm(
    states=['q0','q1','qd'],
    alphabet=['0','1'],
    start='q0',
    accepts=['q0','q1'],
    dfa_delta={
        ('q0','0'):'q0', ('q0','1'):'q1',
        ('q1','1'):'q1', ('q1','0'):'qd',
        ('qd','0'):'qd', ('qd','1'):'qd',
    }
)
PREBUILT_3 = dfa_tm(
    states=['q0','q1','qd'],
    alphabet=['a','b'],
    start='q0',
    accepts=['q0'],
    dfa_delta={
        ('q0','a'):'q1', ('q0','b'):'qd',
        ('q1','b'):'q0', ('q1','a'):'qd',
        ('qd','a'):'qd', ('qd','b'):'qd',
    }
)
PREBUILT_4 = dfa_tm(
    states=['q0','q1','q2','qd'],
    alphabet=['0','1'],
    start='q0',
    accepts=['q2'],
    dfa_delta={
        ('q0','1'):'q1',  ('q0','0'):'qd',
        ('q1','0'):'q2',  ('q1','1'):'qd',
        ('q2','1'):'q1',  ('q2','0'):'qd',
        ('qd','0'):'qd',  ('qd','1'):'qd',
    }
)
PREBUILT_5 = dfa_tm(
    states=['q0','qA'],
    alphabet=['a','b'],
    start='q0',
    accepts=['qA'],
    dfa_delta={
        ('q0','a'):'qA', ('q0','b'):'q0',
        ('qA','a'):'qA', ('qA','b'):'qA',
    }
)

PREBUILT_MT = {
    'regex_aorb_star_abb': PREBUILT_1,
    'regex_0s_1s':        PREBUILT_2,
    'regex_ab_star':      PREBUILT_3,
    'regex_1_01_star_0':  PREBUILT_4,
    'regex_any_a_any':    PREBUILT_5,
}

# ===========
# Aplicación
# ===========

app = Flask(__name__)

INDEX_HTML = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Simulador de Máquina de Turing</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script defer src="https://unpkg.com/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <style>
    :root{ --cell:64px; }
    /* Fondo "de ahuevo": gradiente dinámico + grano sutil */
    body {
      background:
        radial-gradient(1200px 600px at 10% -10%, rgba(99,102,241,.35), transparent 60%),
        radial-gradient(900px 500px at 110% 20%, rgba(236,72,153,.25), transparent 55%),
        radial-gradient(800px 600px at 50% 120%, rgba(45,212,191,.20), transparent 60%),
        #0a0f1c;
    }
    .grain::before{
      content:"";position:fixed;inset:0;pointer-events:none;
      background-image:url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" opacity=".05"><filter id="n"><feTurbulence type="fractalNoise" baseFrequency=".8" numOctaves="4"/></filter><rect width="100%" height="100%" filter="url(%23n)"/></svg>');
      mix-blend-mode:soft-light;
    }
    /* Glassmorphism cards */
    .glass {
      background: rgba(15,23,42,.55);
      border: 1px solid rgba(148,163,184,.15);
      box-shadow: 0 20px 80px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.03);
      backdrop-filter: blur(10px);
    }
    /* Botones */
    .btn{padding:.8rem 1.1rem;border-radius:1rem;background:linear-gradient(135deg,#6366f1,#22d3ee);color:#0b1020;font-weight:800}
    .btn:hover{filter:brightness(1.08)}
    .btn-ghost{padding:.8rem 1.1rem;border-radius:1rem;background:rgba(148,163,184,.12);color:#e2e8f0;font-weight:700;border:1px solid rgba(148,163,184,.18)}
    .btn-ghost:hover{background:rgba(148,163,184,.18)}
    .btn-danger{padding:.8rem 1.1rem;border-radius:1rem;background:linear-gradient(135deg,#fb7185,#ef4444);color:#0b1020;font-weight:800}
    /* Badges */
    .badge{display:inline-flex;align-items:center;gap:.4rem;padding:.25rem .6rem;border-radius:.7rem;font-size:.9rem;font-weight:800}
    .b-yes{background:rgba(16,185,129,.18);border:1px solid rgba(16,185,129,.35);color:#34d399}
    .b-no{background:rgba(244,63,94,.18); border:1px solid rgba(244,63,94,.35); color:#fb7185}
    .b-mid{background:rgba(234,179,8,.18);  border:1px solid rgba(234,179,8,.35);  color:#fbbf24}
    /* Cinta */
    .tape{display:flex;gap:.45rem;padding:1rem;border-radius:1.25rem;background:rgba(2,6,23,.45);border:1px solid rgba(99,102,241,.18);overflow:auto}
    .cell{width:var(--cell);height:calc(var(--cell)*1.25);display:grid;place-items:center;border-radius:.9rem;background:rgba(99,102,241,.12);position:relative}
    .cell span{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:900;font-size:1.5rem;color:#e2e8f0;text-shadow:0 0 18px rgba(99,102,241,.35)}
    .cell.head{outline:3px solid rgba(99,102,241,.8);box-shadow:0 0 1.2rem rgba(99,102,241,.7), 0 10px 30px rgba(0,0,0,.3);transform:translateY(-2px)}
    /* Barra resultado */
    .banner{border-radius:1rem;padding:1rem 1.2rem;font-weight:900}
    .ok{background:linear-gradient(135deg,rgba(16,185,129,.18),rgba(34,197,94,.18));border:1px solid rgba(16,185,129,.38);color:#86efac}
    .bad{background:linear-gradient(135deg,rgba(244,63,94,.18),rgba(239,68,68,.18));border:1px solid rgba(244,63,94,.38);color:#fecaca}
    /* Slider estilizado */
    input[type="range"]{accent-color:#22d3ee}
    /* Select y inputs */
    .inp{width:100%;padding:0.95rem 1rem;border-radius:1rem;background:rgba(2,6,23,.6);border:1px solid rgba(148,163,184,.18);color:#e2e8f0}
    .inp:focus{outline:2px solid #22d3ee;outline-offset:2px}
    /* Progreso */
    .prog{height:.6rem;border-radius:.6rem;background:rgba(148,163,184,.15)}
    .prog > div{height:100%;border-radius:.6rem;background:linear-gradient(90deg,#6366f1,#06b6d4)}
  </style>
</head>
<body class="text-slate-100 grain">
  <div class="max-w-7xl mx-auto p-6" x-data="mtApp()">
    <!-- HERO -->
    <header class="mb-6">
      <div class="glass rounded-2xl p-6 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div class="flex items-center gap-4">
          <div>
            <h1 class="text-3xl md:text-4xl font-extrabold tracking-tight">Simulador de Máquina de Turing</h1>
            <p class="opacity-80 text-sm">Jose Rodrigo Peñate Ortiz</p>
          </div>
        </div>
        <div class="flex items-center gap-2 text-sm">
          <span class="badge b-yes">OK = acepta</span>
          <span class="badge b-no">BAD = rechaza</span>
          <span class="badge b-mid">INT = intermedio</span>
        </div>
      </div>
    </header>

    <!-- GRID PRINCIPAL -->
    <section class="grid grid-cols-1 xl:grid-cols-3 gap-6">
      <!-- CONTROLES -->
      <div class="glass rounded-2xl p-6 xl:col-span-1">
        <h2 class="text-xl font-bold mb-4">Controles</h2>
        <label class="block text-sm mb-1">Cadena</label>
        <input x-model.trim="cadena" class="inp" placeholder="Ej. abb, aabbbb, 0101" />

        <div class="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label class="block text-sm mb-1">Lenguaje</label>
            <select x-model="maquina" class="inp">
              {% for key, label in lang_options %}
              <option :selected="maquina==='{{key}}'" value="{{key}}">{{label}}</option>
              {% endfor %}
            </select>
          </div>
          <div>
            <label class="block text-sm mb-1">Archivo (.txt)</label>
            <input type="file" @change="leerArchivo($event)" accept=".txt" class="inp">
          </div>
        </div>

        <div class="mt-5 grid grid-cols-3 gap-3">
          <button @click="simular()" class="btn text-sm">Simular</button>
          <button @click="autoPlay()" class="btn-ghost text-sm">Auto</button>
          <button @click="stopAuto()" class="btn-danger text-sm">Detener</button>
        </div>

        <div class="mt-6 grid grid-cols-1 sm:grid-cols-2 gap-5">
          <div>
            <label class="block text-xs mb-1 opacity-80">Velocidad (ms por paso)</label>
            <input type="range" min="100" max="1200" step="20" x-model.number="velocidad" class="w-full">
            <div class="text-xs opacity-70 mt-1" x-text="velocidad + ' ms'"></div>
          </div>
          <div>
            <label class="block text-xs mb-1 opacity-80">Tamaño de celda (px)</label>
            <input type="range" min="44" max="96" step="2" x-model.number="cellSize" class="w-full" @input="aplicarTamano()">
            <div class="text-xs opacity-70 mt-1" x-text="cellSize + ' px'"></div>
          </div>
        </div>

        <template x-if="lineas.length">
          <div class="mt-6">
            <h3 class="text-sm font-semibold mb-2">Entradas del archivo</h3>
            <div class="max-h-56 overflow-y-auto space-y-2 pr-1">
              <template x-for="(l,i) in lineas" :key="i">
                <button
                  class="w-full text-left px-3 py-2 rounded-xl bg-[rgba(2,6,23,.55)] border border-[rgba(148,163,184,.18)] hover:bg-[rgba(2,6,23,.75)]"
                  :class="{'ring-2 ring-cyan-400': i===seleccion}"
                  @click="seleccion=i; cadena=lineas[i]"
                  x-text="l"></button>
              </template>
            </div>
          </div>
        </template>
      </div>

      <!-- SIMULACIÓN / RESULTADOS -->
      <div class="xl:col-span-2 space-y-6">
        <!-- Tarjeta estado y veredictos -->
        <div class="glass rounded-2xl p-6">
          <div class="flex flex-col md:flex-row md:items-center gap-3 md:gap-6">
            <div class="flex-1">
              <div class="text-sm opacity-80">Regex seleccionada</div>
              <div class="font-mono text-lg text-cyan-300 break-all" x-text="resultado?.regex || '—'"></div>
            </div>
            <div class="flex flex-wrap items-center gap-2">
              <span :class="resultado?.regex_acepta ? 'badge b-yes' : 'badge b-no'"
                    x-text="resultado?.regex_acepta ? 'Regex: acepta' : 'Regex: rechaza'"></span>
              <span :class="resultado?.tm_acepta ? 'badge b-yes' : 'badge b-no'"
                    x-text="resultado?.tm_acepta ? 'MT: acepta' : 'MT: rechaza'"></span>
            </div>
          </div>

          <div class="mt-5">
            <div class="flex flex-wrap items-center gap-3 text-sm">
              <span class="opacity-80">Estado actual:</span>
              <span class="font-mono text-base px-2 py-1 rounded-lg bg-[rgba(2,6,23,.55)] border border-[rgba(148,163,184,.18)]"
                    x-text="estado || '—'"></span>
              <span class="badge"
                    :class="tipoEstadoBadge()"
                    x-text="tipoEstadoTexto()"></span>
              <div class="ml-auto text-xs opacity-80">
                Paso <span x-text="paso"></span> / <span x-text="Math.max(0, traza.length-1)"></span>
              </div>
            </div>

            <!-- Barra de progreso + scrub -->
            <div class="mt-3">
              <div class="prog"><div :style="`width:${progreso()}%`"></div></div>
              <input class="w-full mt-2" type="range"
                     :max="Math.max(0, traza.length-1)"
                     min="0" step="1"
                     x-model.number="paso"
                     @input="paint()">
            </div>
          </div>

          <!-- Banner de resultado final -->
          <template x-if="finalizado">
            <div class="mt-5 banner" :class="resultado?.tm_acepta ? 'ok' : 'bad'">
              <div class="text-2xl tracking-wide" x-text="resultado?.tm_acepta ? 'ACEPTADA' : 'RECHAZADA'"></div>
              <div class="text-xs opacity-90 mt-1">
                Estado final:
                <span class="font-mono" x-text="resultado?.estadisticas?.estado_final"></span> ·
                Pasos: <span x-text="resultado?.estadisticas?.pasos"></span>
              </div>
            </div>
          </template>
        </div>

        <!-- Cinta -->
        <div class="glass rounded-2xl p-6">
          <h3 class="text-sm font-semibold mb-3">Cinta</h3>
          <div class="tape" x-ref="tape"></div>
        </div>
      </div>
    </section>

    <footer class="mt-8 text-xs opacity-60 text-center">
      Lenguajes Formales y Autómatas · Simulador MT
    </footer>
  </div>

  <script>
    function cell(ch, i, head){
      return `<div class="cell ${i===head?'head':''}"><span>${ch}</span></div>`;
    }
    function renderTape(el, cinta, pos){
      el.innerHTML = cinta.split('').map((c,i)=>cell(c,i,pos)).join('');
      // scroll para mantener el head a la vista
      const headEl = el.querySelector('.head');
      if(headEl){
        const rect = headEl.getBoundingClientRect();
        const parentRect = el.getBoundingClientRect();
        if(rect.right > parentRect.right) el.scrollLeft += (rect.right - parentRect.right) + 24;
        if(rect.left < parentRect.left)   el.scrollLeft -= (parentRect.left - rect.left) + 24;
      }
    }
    function mtApp(){
      return {
        cadena:'10', maquina:'regex_1_01_star_0',
        lineas:[], seleccion:0,
        resultado:null, traza:[], paso:0, estado:'',
        finalizado:false, timer:null,
        velocidad: 260, cellSize: 64,

        aplicarTamano(){
          document.documentElement.style.setProperty('--cell', this.cellSize + 'px');
        },
        progreso(){
          if(!this.traza.length) return 0;
          const max = Math.max(1, this.traza.length-1);
          return Math.min(100, (this.paso / max) * 100);
        },

        async simular(){
          if(!this.cadena) return;
          this.stopAuto();
          const res = await fetch('/api/simular',{
            method:'POST',
            headers:{'Content-Type':'application/json'},
            body: JSON.stringify({cadena:this.cadena, maquina:this.maquina})
          });
          this.resultado = await res.json();
          this.traza = this.resultado.pasos || [];
          this.paso = 0;
          this.finalizado = false;
          this.paint();
        },

        async autoPlay(){
          await this.simular();
          let i=1; // ya se pintó el 0
          this.timer = setInterval(()=>{
            if(i>=this.traza.length){
              clearInterval(this.timer);
              this.timer=null;
              this.finalizado = true;
              return;
            }
            this.paso = i;
            this.paint();
            i++;
          }, this.velocidad);
        },

        stopAuto(){
          if(this.timer){ clearInterval(this.timer); this.timer=null; }
        },

        paint(){
          if(!this.traza.length) return;
          const snap = this.traza[this.paso];
          this.estado = snap.estado;
          this.finalizado = (this.paso === this.traza.length - 1);
          renderTape(this.$refs.tape, snap.cinta, snap.pos);
        },

        tipoEstadoActual(){
          if(!this.traza.length) return 'N';
          return this.traza[this.paso]?.tipo || 'N';
        },
        tipoEstadoTexto(){
          const t = this.tipoEstadoActual();
          if(t==='A') return 'Estado de aceptación';
          if(t==='R') return 'Estado de rechazo';
          return 'Estado intermedio';
        },
        tipoEstadoBadge(){
          const t = this.tipoEstadoActual();
          if(t==='A') return 'badge b-yes';
          if(t==='R') return 'badge b-no';
          return 'badge b-mid';
        },

        async leerArchivo(ev){
          const f = ev.target.files[0];
          if(!f) return;
          const form = new FormData();
          form.append('archivo', f);
          const res = await fetch('/api/subir',{method:'POST', body:form});
          const j = await res.json();
          this.lineas = j.lineas || [];
          if(this.lineas.length){ this.cadena = this.lineas[0]; }
        }
      }
    }
  </script>
</body>
</html>
"""

@app.get("/")
def home():
    return render_template_string(INDEX_HTML, lang_options=LANG_OPTIONS)

@app.post("/api/simular")
def api_simular():
    data = request.get_json(force=True, silent=True) or {}
    cadena = data.get('cadena', '')
    clave = data.get('maquina', 'regex_aorb_star_abb')

    patron = REGEX_SUITE.get(clave)
    regex_ok = bool(re.fullmatch(patron, cadena)) if patron else None

    mt_data = PREBUILT_MT[clave]
    tm = TuringMachine(**mt_data)
    traza = tm.run(cadena, max_steps=10000)

    return jsonify({
        'regex': patron,
        'regex_acepta': regex_ok,
        'tm_acepta': tm.halted and tm.accepted,
        'pasos': traza,  # trae 'tipo': "A" | "R" | "N"
        'estadisticas': {
            'pasos': len(traza),
            'estado_final': tm.current_state,
        }
    })

@app.post("/api/subir")
def api_subir():
    if 'archivo' in request.files:
        f = request.files['archivo']
        contenido = f.read().decode('utf-8', errors='ignore')
        lineas = [l.strip() for l in contenido.splitlines() if l.strip() != '']
        return jsonify({'ok': True, 'lineas': lineas})
    contenido = request.form.get('texto', '')
    lineas = [l.strip() for l in contenido.splitlines() if l.strip() != '']
    return jsonify({'ok': True, 'lineas': lineas})

if __name__ == "__main__":
    app.run(debug=True)
