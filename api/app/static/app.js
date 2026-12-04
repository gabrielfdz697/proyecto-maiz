"use strict";
const API_BASE = "https://proyecto-maiz-api.onrender.com";

const API = API_BASE;
const $ = (id) => document.getElementById(id);
const NOMBRES = {Blight: "Tizón foliar", Common_Rust: "Roya común", Gray_Leaf_Spot: "Mancha gris", Healthy: "Sana"};
const nombre = (c) => NOMBRES[c] || c;
const pct = (p) => (p * 100).toFixed(1) + " %";

function vista(cual) {
  $("vista-diag").hidden = cual !== "diag";
  $("vista-hist").hidden = cual !== "hist";
  $("tab-diag").classList.toggle("activa", cual === "diag");
  $("tab-hist").classList.toggle("activa", cual === "hist");
  if (cual === "hist") cargarHistorial();
}
$("tab-diag").onclick = () => vista("diag");
$("tab-hist").onclick = () => vista("hist");

function mostrarError(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; }

function el(tag, texto, clase) {              // textContent siempre: los datos del historial vienen de otros dispositivos
  const e = document.createElement(tag);
  if (texto !== undefined) e.textContent = texto;
  if (clase) e.className = clase;
  return e;
}

// ---------- Parcela y sincronización (como en la app móvil) ----------
let modeloActual = "";
let sincronizando = false;
let pendientes = [];
try { pendientes = JSON.parse(localStorage.getItem("pendientes") || "[]"); } catch { pendientes = []; }
function guardarPendientes() { try { localStorage.setItem("pendientes", JSON.stringify(pendientes)); } catch { /* sin almacenamiento: quedan en memoria */ } }

try { $("parcela").value = localStorage.getItem("parcela") || ""; } catch { /* sin almacenamiento */ }
$("parcela").addEventListener("input", () => { try { localStorage.setItem("parcela", $("parcela").value.trim()); } catch { /* sin almacenamiento */ } });

function fechaIsoLocal() {                     // "2026-12-04T12:30:00" en la hora del usuario
  return new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 19);
}
function textoSinc(msg) {
  const n = pendientes.length;
  $("sinc-estado").textContent = (msg ? msg + " " : "") + `Pendientes de enviar: ${n}.`;
}

async function sincronizar() {
  if (sincronizando) return;
  if (!pendientes.length) { textoSinc("No hay diagnósticos pendientes de enviar."); return; }
  sincronizando = true;
  $("btn-sinc").disabled = true;
  textoSinc(`Enviando ${pendientes.length} diagnóstico(s)…`);
  let enviados = 0, problema = "";
  for (const d of [...pendientes]) {
    try {
      const resp = await fetch(API + "/resultados", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(d)});
      if (!resp.ok) { problema = `El servidor respondió con el código ${resp.status}.`; break; }
      pendientes = pendientes.filter((x) => x !== d);
      guardarPendientes();
      enviados++;
    } catch { problema = "Sin conexión con el servidor. Revise la red."; break; }
  }
  sincronizando = false;
  $("btn-sinc").disabled = false;
  textoSinc(problema ? `${problema} Enviados: ${enviados}.` : `Sincronizado: ${enviados} diagnóstico(s) enviado(s).`);
}
$("btn-sinc").onclick = sincronizar;
textoSinc("");

async function estado() {
  try {
    const r = await (await fetch(API + "/salud")).json();
    modeloActual = r.modelo || "";
    $("estado").textContent = `● en línea · ${r.modelo} · umbral ${r.umbral}`;
  } catch { $("estado").textContent = "● sin conexión"; }
}

$("archivo").addEventListener("change", async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  mostrarError("");
  $("img-previa").src = URL.createObjectURL(f);
  $("previa").hidden = false;
  const caja = $("resultado");
  caja.className = "resultado";
  caja.replaceChildren(el("p", "Analizando…"));
  const datos = new FormData();
  datos.append("imagen", f);
  const t0 = performance.now();
  try {
    const resp = await fetch(API + "/predecir", {method: "POST", body: datos});
    const r = await resp.json();
    if (!resp.ok) throw new Error(r.detail || "Error del servidor");
    const ms = Math.round(performance.now() - t0);
    caja.className = "resultado" + (r.concluyente ? "" : " nc");
    const partes = [
      el("h2", r.concluyente ? nombre(r.clase) : "No concluyente"),
      el("p", r.concluyente ? `Confianza: ${pct(r.probabilidad)}`
        : `La confianza máxima (${pct(r.probabilidad)}, ${nombre(r.clase_mas_probable)}) no llega al umbral de ${pct(r.umbral)}. Tome otra foto con mejor luz y más cerca de la hoja.`),
    ];
    for (const [c, p] of Object.entries(r.probabilidades)) {
      const fila = el("div", undefined, "barra");
      const barra = el("div"); const i = el("i"); i.style.width = (p * 100) + "%"; barra.append(i);
      fila.append(el("span", nombre(c)), barra, el("span", pct(p)));
      partes.push(fila);
    }
    const t = r.tiempos_ms;
    partes.push(el("p", `Cómputo ${t.total} ms (preproceso ${t.preproceso} + inferencia ${t.inferencia})` +
      `${t.primera_inferencia ? " · primera inferencia" : ""} · ida y vuelta en red ${ms} ms`, "tiempos"));
    caja.replaceChildren(...partes);
    pendientes.push({fecha: fechaIsoLocal(), clase: r.clase_mas_probable, probabilidad: r.probabilidad,
      concluyente: r.concluyente, parcela: $("parcela").value.trim(),
      dispositivo: "Navegador web (" + (navigator.platform || "desconocido") + ")", modelo: modeloActual});
    guardarPendientes();
    textoSinc("Diagnóstico guardado (pendiente de enviar).");
  } catch (e) {
    $("previa").hidden = true;
    mostrarError(e.message);
  }
});

async function cargarHistorial() {
  const q = new URLSearchParams();
  if ($("f-parcela").value) q.set("parcela", $("f-parcela").value);
  if ($("f-desde").value) q.set("desde", $("f-desde").value);
  if ($("f-hasta").value) q.set("hasta", $("f-hasta").value);
  const cuerpo = $("filas");
  try {
    const r = await (await fetch(API + "/resultados?" + q)).json();
    const sel = $("f-parcela"), actual = sel.value;
    sel.replaceChildren(new Option("Todas", ""), ...r.parcelas.map((p) => new Option(p, p)));
    sel.value = actual;
    const nc = r.resultados.filter((x) => !x.concluyente).length;
    $("resumen").textContent = `${r.resultados.length} diagnóstico(s)` + (nc ? `, ${nc} no concluyente(s)` : "") + ".";
    cuerpo.replaceChildren(...r.resultados.map((x) => {
      const tr = el("tr");
      tr.append(el("td", x.fecha.replace("T", " ").slice(0, 19)), el("td", x.parcela || "—"), el("td", x.dispositivo || "—"),
        el("td", x.concluyente ? nombre(x.clase) : "No concluyente", x.concluyente ? "" : "nc"),
        el("td", pct(x.probabilidad)), el("td", x.modelo || "—"));
      return tr;
    }));
  } catch { $("resumen").textContent = "No se pudo cargar el historial."; }
}
$("filtros").addEventListener("submit", (e) => { e.preventDefault(); cargarHistorial(); });
$("f-limpiar").onclick = () => { $("f-parcela").value = ""; $("f-desde").value = ""; $("f-hasta").value = ""; cargarHistorial(); };

estado();