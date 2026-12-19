/**
 * Automatizador auto-reanudable de Google Apps Script para crear los 100 Google Forms
 * de 50 preguntas (F001..F100 = 5,000 reseñas ciegas de Semillas de Vegetales)
 * con diseño visual optimizado para reducir fatiga del anotador:
 *   - 5 páginas de 10 preguntas por formulario (barra de progreso real 20%..100%).
 *   - Separadores visuales limpios, etiquetas en negrita Unicode e íconos discretos.
 *   - Opciones con semáforo visual: 🟢 Positivo | 🟡 Neutral | 🔴 Negativo.
 *
 * Flujo recomendado:
 *   1. Ejecuta 'detenerYLimpiarVersionAnterior' (detiene tandas previas y manda a papelera formularios planos).
 *   2. Ejecuta 'crearSoloF001DePrueba' (~45 s) para revisar visualmente F001 antes de lanzar los 100.
 *   3. Cuando te guste F001, ejecuta 'iniciarCreacion100Formularios' (salta F001 y crea F002..F100 solo).
 */

const NOMBRE_CSV_FUENTE = 'formularios_5000_para_google_forms.csv';
const NOMBRE_CARPETA_RAIZ = 'Formularios_Vegetales_50';
const NOMBRE_SUBCARPETA_RESP = 'Respuestas_Sheets';
const NOMBRE_SHEET_INDICE = 'INDICE_100_FORMULARIOS_VEGETALES';
const NOMBRE_TAB_INDICE = 'LISTA_PARA_ENVIAR_ANOTADORES';
const NOMBRE_CSV_SALIDA = 'lista_100_formularios_para_anotadores.csv';
const TOTAL_FORMULARIOS = 100;
const PREGUNTAS_POR_PAGINA = 10;
const MAX_MS_POR_EJECUCION = 225000; // 3 min 45 s (margen seguro bajo límite de 6 min)

const SEPARADOR = '──────────────────────────────';

function detenerAutomatizacion() {
  limpiarDisparadores_('continuarCreacionFormularios');
  Logger.log('Disparadores automáticos detenidos.');
}

function detenerYLimpiarVersionAnterior() {
  limpiarDisparadores_('continuarCreacionFormularios');
  const carpetaRaiz = obtenerOCrearCarpeta_(DriveApp.getRootFolder(), NOMBRE_CARPETA_RAIZ);

  // Enviar a papelera los formularios antiguos dentro de la carpeta raíz (sin tocar el CSV fuente ni el .gs)
  const files = carpetaRaiz.getFiles();
  let movidos = 0;
  while (files.hasNext()) {
    const f = files.next();
    const nombre = f.getName();
    if (nombre === NOMBRE_CSV_FUENTE || nombre.endsWith('.gs')) continue;
    if (f.getMimeType() === MimeType.GOOGLE_FORMS || nombre === NOMBRE_CSV_SALIDA) {
      f.setTrashed(true);
      movidos++;
    }
  }

  // Vaciar filas del índice conservando encabezados
  const itIdx = carpetaRaiz.getFilesByName(NOMBRE_SHEET_INDICE);
  if (itIdx.hasNext()) {
    const ss = SpreadsheetApp.openById(itIdx.next().getId());
    const hoja = ss.getSheetByName(NOMBRE_TAB_INDICE) || ss.getSheets()[0];
    if (hoja.getLastRow() > 1) {
      hoja.deleteRows(2, hoja.getLastRow() - 1);
    }
    SpreadsheetApp.flush();
  }

  Logger.log('Limpieza completada. Archivos anteriores enviados a papelera: ' + movidos);
}

function crearSoloF001DePrueba() {
  limpiarDisparadores_('continuarCreacionFormularios');
  procesarPendientes_(1, false);
}

function iniciarCreacion100Formularios() {
  procesarPendientes_(TOTAL_FORMULARIOS, true);
}

function continuarCreacionFormularios() {
  procesarPendientes_(TOTAL_FORMULARIOS, true);
}

function procesarPendientes_(hastaNum, autoReanudar) {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(5000)) {
    Logger.log('Otra instancia ya está en ejecución; saliendo para evitar duplicados.');
    return;
  }
  try {
    const t0 = Date.now();
    limpiarDisparadores_('continuarCreacionFormularios');

  const carpetaRaiz = obtenerOCrearCarpeta_(DriveApp.getRootFolder(), NOMBRE_CARPETA_RAIZ);
  const carpetaResp = obtenerOCrearCarpeta_(carpetaRaiz, NOMBRE_SUBCARPETA_RESP);
  const datos = cargarDatosFuente_(carpetaRaiz);

  const headers = datos[0].map(function (h) { return String(h).replace(/^\uFEFF/, '').trim(); });
  const idx = {};
  headers.forEach(function (h, i) { idx[h] = i; });

  const porForm = {};
  for (let r = 1; r < datos.length; r++) {
    const fila = datos[r];
    if (!fila || fila.length < headers.length) continue;
    const fid = String(fila[idx['formulario_id']] || '').trim();
    if (!fid) continue;
    if (!porForm[fid]) porForm[fid] = [];
    porForm[fid].push(fila);
  }

  const ssIndice = obtenerOCrearIndice_(carpetaRaiz);
  const hoja = ssIndice.getSheetByName(NOMBRE_TAB_INDICE);
  const yaCreados = obtenerYaCreados_(hoja);
  const librosResp = {};

  let creadosEnEstaTanda = 0;
  let quedanPendientes = false;

  for (let n = 1; n <= hastaNum; n++) {
    const fid = 'F' + String(n).padStart(3, '0');
    if (yaCreados[fid]) continue;

    const filas = porForm[fid];
    if (!filas || filas.length === 0) continue;

    if (autoReanudar && (Date.now() - t0 >= MAX_MS_POR_EJECUCION)) {
      quedanPendientes = true;
      break;
    }

    const bloqueIdx = Math.floor((n - 1) / 10);
    const bIni = 'F' + String(bloqueIdx * 10 + 1).padStart(3, '0');
    const bFin = 'F' + String(Math.min((bloqueIdx + 1) * 10, TOTAL_FORMULARIOS)).padStart(3, '0');
    const bloqueEtq = bIni + '_a_' + bFin;

    if (!librosResp[bloqueEtq]) {
      librosResp[bloqueEtq] = obtenerOCrearLibroRespuestas_(carpetaResp, 'Respuestas_Vegetales_' + bloqueEtq);
    }
    const ssResp = librosResp[bloqueEtq];

    const form = FormApp.create('🌱 Evaluación de Reseñas Agrícolas — ' + fid + ' (' + filas.length + ' reseñas)');
    form.setDescription(
      '📌 𝗜𝗡𝗦𝗧𝗥𝗨𝗖𝗖𝗜𝗢𝗡𝗘𝗦 𝗥𝗔́𝗣𝗜𝗗𝗔𝗦\n' +
      SEPARADOR + '\n' +
      '1. Lee el nombre del producto (🌱) y su descripción breve (📋) para tener contexto.\n' +
      '2. Revisa la reseña del comprador en español (💬) y en inglés original (🇺🇸).\n' +
      '3. Elige el sentimiento general hacia el producto:\n' +
      '   • 🟢 Positivo: experiencia satisfactoria, germinación o producto acorde a lo esperado.\n' +
      '   • 🟡 Neutral: comentario mixto, ambiguo, informativo o sin polaridad clara.\n' +
      '   • 🔴 Negativo: queja, no germinó, producto dañado o distinto a lo anunciado.\n' +
      SEPARADOR + '\n' +
      'El formulario está dividido en 5 bloques cortos de 10 preguntas. ¡Muchas gracias por tu apoyo!'
    );
    form.setCollectEmail(false);
    form.setProgressBar(true);
    form.setLimitOneResponsePerUser(false);
    form.setConfirmationMessage('✅ ¡Listo! Tus 50 respuestas del formulario ' + fid + ' quedaron registradas. ¡Muchas gracias!');

    form.addTextItem()
      .setTitle('👤 Nombre o clave del anotador')
      .setHelpText('Ejemplo: Anotador_1 o tus iniciales (se usa solo para verificar concordancia entre evaluadores).')
      .setRequired(true);

    const totalPaginas = Math.ceil(filas.length / PREGUNTAS_POR_PAGINA);

    for (let k = 0; k < filas.length; k++) {
      if (k % PREGUNTAS_POR_PAGINA === 0) {
        const pagNum = Math.floor(k / PREGUNTAS_POR_PAGINA) + 1;
        const pIni = k + 1;
        const pFin = Math.min(k + PREGUNTAS_POR_PAGINA, filas.length);
        form.addPageBreakItem()
          .setTitle('📂 Bloque ' + pagNum + ' de ' + totalPaginas + ' · Preguntas ' + pIni + ' a ' + pFin)
          .setHelpText('Formulario ' + fid + ' — Evalúa estas ' + (pFin - pIni + 1) + ' reseñas usando el título y descripción breve como contexto.');
      }

      const fila = filas[k];
      const num = String(fila[idx['pregunta_num']] || (k + 1)).trim();
      const vegId = String(fila[idx['veg_id']] || '').trim();
      const titEs = recortar_(fila[idx['titulo_producto_es']], 320);
      const descBreveEs = recortar_(fila[idx['descripcion_breve_es']], 420);
      const comEs = recortar_(fila[idx['comentario_traduccion_es']], 1350);
      const comEn = recortar_(fila[idx['comentario_original_en']], 1550);

      const item = form.addMultipleChoiceItem();
      item.setTitle('🌱 ' + num + '. [ID ' + vegId + '] ' + titEs);
      item.setHelpText(
        '📋 𝗗𝗘𝗦𝗖𝗥𝗜𝗣𝗖𝗜𝗢́𝗡 𝗕𝗥𝗘𝗩𝗘:\n' +
        descBreveEs + '\n' +
        SEPARADOR + '\n' +
        '💬 𝗥𝗘𝗦𝗘𝗡̃𝗔 (𝗘𝘀𝗽𝗮𝗻̃𝗼𝗹):\n' +
        '«' + comEs + '»\n\n' +
        '🇺🇸 𝗥𝗘𝗩𝗜𝗘𝗪 (𝗘𝗻𝗴𝗹𝗶𝘀𝗵):\n' +
        '“' + comEn + '”\n' +
        SEPARADOR + '\n' +
        '👉 Selecciona la polaridad de la reseña:'
      );
      item.setChoices([
        item.createChoice('🟢 Positivo'),
        item.createChoice('🟡 Neutral'),
        item.createChoice('🔴 Negativo'),
      ]);
      item.setRequired(true);
    }

    try {
      form.setDestination(FormApp.DestinationType.SPREADSHEET, ssResp.getId());
    } catch (e) {
      Logger.log('Aviso vinculando destino de respuestas en ' + fid + ': ' + e);
    }

    const fileForm = DriveApp.getFileById(form.getId());
    fileForm.moveTo(carpetaRaiz);

    const urlCompleta = form.getPublishedUrl();
    let urlCorta = urlCompleta;
    try {
      urlCorta = form.shortenFormUrl(urlCompleta);
    } catch (e) {
      urlCorta = urlCompleta;
    }

    hoja.appendRow([
      fid,
      bloqueEtq,
      filas.length,
      urlCorta,
      urlCompleta,
      '',
      '',
      '',
      'Listo para enviar',
      ssResp.getUrl(),
      form.getEditUrl(),
    ]);
    yaCreados[fid] = true;
    creadosEnEstaTanda++;
    Logger.log('Creado ' + fid + ': ' + urlCorta);
    Utilities.sleep(250);
  }

  SpreadsheetApp.flush();
  exportarListaCSV_(carpetaRaiz, hoja);

  const totalActual = Object.keys(yaCreados).length;
  if (autoReanudar && (quedanPendientes || totalActual < hastaNum)) {
    ScriptApp.newTrigger('continuarCreacionFormularios')
      .timeBased()
      .after(65 * 1000)
      .create();
    Logger.log('Tanda completada (+' + creadosEnEstaTanda + '). Progreso: ' + totalActual + '/' + hastaNum + '. Siguiente tanda en 65 s.');
  } else {
    Logger.log('¡COMPLETADO! Formularios listos: ' + totalActual + '/' + hastaNum + ' -> ' + ssIndice.getUrl());
  }
  } finally {
    lock.releaseLock();
  }
}

function limpiarDuplicadosDriveYIndice() {
  const carpetaRaiz = obtenerOCrearCarpeta_(DriveApp.getRootFolder(), NOMBRE_CARPETA_RAIZ);
  const ssIndice = obtenerOCrearIndice_(carpetaRaiz);
  const hoja = ssIndice.getSheetByName(NOMBRE_TAB_INDICE);
  const lastRow = hoja.getLastRow();
  if (lastRow <= 2) return;

  const vals = hoja.getRange(2, 1, lastRow - 1, hoja.getLastColumn()).getValues();
  const vistos = {};
  const filasABorrar = [];
  let formsPapelera = 0;

  // Conservar la primera fila de cada formulario_id y mandar duplicados a papelera
  for (let i = 0; i < vals.length; i++) {
    const fid = String(vals[i][0] || '').trim();
    const urlEditar = String(vals[i][10] || '');
    if (!fid) continue;
    if (vistos[fid]) {
      filasABorrar.push(i + 2);
      const m = urlEditar.match(/\/d\/([a-zA-Z0-9_-]+)/);
      if (m && m[1]) {
        try {
          DriveApp.getFileById(m[1]).setTrashed(true);
          formsPapelera++;
        } catch (e) {}
      }
    } else {
      vistos[fid] = true;
    }
  }

  for (let j = filasABorrar.length - 1; j >= 0; j--) {
    hoja.deleteRow(filasABorrar[j]);
  }
  SpreadsheetApp.flush();
  exportarListaCSV_(carpetaRaiz, hoja);
  Logger.log('Duplicados eliminados del índice: ' + filasABorrar.length + ' | Formularios extra en papelera: ' + formsPapelera);
}

function cargarDatosFuente_(carpetaRaiz) {
  let it = carpetaRaiz.getFilesByName(NOMBRE_CSV_FUENTE);
  if (!it.hasNext()) {
    it = DriveApp.getFilesByName(NOMBRE_CSV_FUENTE);
  }
  if (it.hasNext()) {
    const file = it.next();
    const contenido = file.getBlob().getDataAsString('UTF-8').replace(/^\uFEFF/, '');
    try {
      file.moveTo(carpetaRaiz);
    } catch (e) {}
    return Utilities.parseCsv(contenido);
  }

  try {
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    if (ss) {
      const sh = ss.getSheetByName('formularios_5000_para_google_forms') || ss.getActiveSheet();
      const vals = sh.getDataRange().getValues();
      if (vals.length > 100) return vals;
    }
  } catch (e) {}

  throw new Error('No se encontró "' + NOMBRE_CSV_FUENTE + '" en Google Drive ni en la hoja activa.');
}

function obtenerOCrearCarpeta_(padre, nombre) {
  const it = padre.getFoldersByName(nombre);
  return it.hasNext() ? it.next() : padre.createFolder(nombre);
}

function obtenerOCrearIndice_(carpetaRaiz) {
  const it = carpetaRaiz.getFilesByName(NOMBRE_SHEET_INDICE);
  let ss;
  if (it.hasNext()) {
    ss = SpreadsheetApp.openById(it.next().getId());
  } else {
    ss = SpreadsheetApp.create(NOMBRE_SHEET_INDICE);
    DriveApp.getFileById(ss.getId()).moveTo(carpetaRaiz);
  }
  let hoja = ss.getSheetByName(NOMBRE_TAB_INDICE);
  if (!hoja) {
    hoja = ss.getSheets()[0];
    hoja.setName(NOMBRE_TAB_INDICE);
  }
  if (hoja.getLastRow() === 0) {
    hoja.appendRow([
      'formulario_id',
      'bloque',
      'n_preguntas',
      'url_responder_corta',
      'url_responder_completa',
      'anotador_1',
      'anotador_2',
      'anotador_3',
      'estado',
      'url_hoja_respuestas',
      'url_editar',
    ]);
    hoja.setFrozenRows(1);
  }
  return ss;
}

function obtenerOCrearLibroRespuestas_(carpetaResp, nombre) {
  const it = carpetaResp.getFilesByName(nombre);
  if (it.hasNext()) {
    return SpreadsheetApp.openById(it.next().getId());
  }
  const ss = SpreadsheetApp.create(nombre);
  DriveApp.getFileById(ss.getId()).moveTo(carpetaResp);
  return ss;
}

function obtenerYaCreados_(hoja) {
  const mapa = {};
  const lastRow = hoja.getLastRow();
  if (lastRow <= 1) return mapa;
  const vals = hoja.getRange(2, 1, lastRow - 1, 1).getValues();
  for (let i = 0; i < vals.length; i++) {
    const fid = String(vals[i][0] || '').trim();
    if (fid) mapa[fid] = true;
  }
  return mapa;
}

function exportarListaCSV_(carpetaRaiz, hoja) {
  const vals = hoja.getDataRange().getValues();
  const lineas = vals.map(function (row) {
    return row.map(function (cell) {
      const s = String(cell === null || cell === undefined ? '' : cell).replace(/"/g, '""');
      return '"' + s + '"';
    }).join(',');
  });
  const csvTexto = '\uFEFF' + lineas.join('\r\n');
  const it = carpetaRaiz.getFilesByName(NOMBRE_CSV_SALIDA);
  if (it.hasNext()) {
    it.next().setContent(csvTexto);
  } else {
    carpetaRaiz.createFile(NOMBRE_CSV_SALIDA, csvTexto, MimeType.CSV);
  }
}

function limpiarDisparadores_(nombreFuncion) {
  const triggers = ScriptApp.getProjectTriggers();
  for (let i = 0; i < triggers.length; i++) {
    if (triggers[i].getHandlerFunction() === nombreFuncion) {
      ScriptApp.deleteTrigger(triggers[i]);
    }
  }
}

function recortar_(valor, maxChars) {
  const s = String(valor === null || valor === undefined ? '' : valor).trim();
  if (s.length <= maxChars) return s;
  return s.slice(0, maxChars - 3).trim() + '...';
}
