let modeloCNN;
const CLASSES = ['Non Demented', 'Very Mild Demented', 'Mild Demented', 'Moderate Demented'];
const resultadoDiv = document.getElementById('resultado');
const barrasDiv = document.getElementById('barrasProbabilidad');
const evalPanel = document.getElementById('evalPanel');
const loader = document.getElementById('loader');
const mriPreview = document.getElementById('mriPreview');

// PARTE CORREGIDA: Ahora carga el modelo entrenado de Colab en lugar de crearlo de cero
async function inicializarModelo() {
    try {
        resultadoDiv.innerText = "Cargando el cerebro entrenado de la IA...";
        
        // Cargar el modelo desde tu carpeta local modelo_web
        modeloCNN = await tf.loadLayersModel('./modelo_web/model.json');
        
        resultadoDiv.innerText = "¡IA lista y entrenada! Por favor sube una imagen.";
        console.log("Modelo cargado exitosamente");
        
    } catch (error) {
        resultadoDiv.innerHTML = `<span style="color: #ff4d4d;">Error al cargar: ${error.message}</span>`;
        console.error("Detalles del error:", error);
    }
}

// Lógica para capturar la imagen del usuario
document.getElementById('imageUpload').addEventListener('change', (evento) => {
    const file = evento.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        mriPreview.src = e.target.result;
        mriPreview.style.display = 'block';
        mriPreview.onload = () => clasificarImagen(mriPreview);
    };
    reader.readAsDataURL(file);
});

// Preprocesamiento, Inferencia y Visualización
async function clasificarImagen(imgElement) {
    if (!modeloCNN) return;

    loader.style.display = 'block';
    resultadoDiv.innerText = "Analizando...";
    barrasDiv.innerHTML = '';
    evalPanel.style.display = 'none';

    // 1. Preprocesamiento directo
    const tensorImg = tf.browser.fromPixels(imgElement)
        .resizeBilinear([128, 128])
        .toFloat();
    
    // ATENCIÓN: Si después de este cambio te sigue saliendo NaN, 
    // borra la siguiente línea (.div(255.0)), ya que significa que 
    // tu modelo en Python no necesita normalización.
    const tensorNormalizado = tensorImg.div(255.0); 
    
    const tensorExpandido = tensorNormalizado.expandDims(0);

    // 2. Inferencia usando await (más seguro que dataSync)
    const predicciones = modeloCNN.predict(tensorExpandido);
    const resultadosCrudos = await predicciones.data();
    
    // 3. Conversión a un Arreglo Estándar de JavaScript
    const probabilidades = Array.from(resultadosCrudos);
    
    // Encontrar el índice ganador
    const indiceGanador = probabilidades.indexOf(Math.max(...probabilidades));

    // 4. Limpiar la memoria de la tarjeta gráfica manualmente
    tensorImg.dispose();
    tensorNormalizado.dispose();
    tensorExpandido.dispose();
    predicciones.dispose();

    loader.style.display = 'none';

    // 5. Visualización (Tu lógica original estaba perfecta)
    const confianzaGanadora = (probabilidades[indiceGanador] * 100).toFixed(2);
    resultadoDiv.innerHTML = `
        <span style="color: #0056b3;">Diagnóstico Principal:</span> ${CLASSES[indiceGanador]}<br>
        <span style="color: #555; font-size: 0.8em;">Confianza: ${confianzaGanadora}%</span>
    `;

    let htmlBarras = '<h3 style="margin-top:20px;">Probabilidades por clase:</h3>';
    probabilidades.forEach((prob, index) => {
        const porcentaje = (prob * 100).toFixed(2);
        htmlBarras += `
            <div class="bar-label">${CLASSES[index]} (${porcentaje}%)</div>
            <div class="bar-container">
                <div class="bar-fill" style="width: ${porcentaje}%;"></div>
            </div>
        `;
    });
    barrasDiv.innerHTML = htmlBarras;

    evalPanel.style.display = 'block';
}

// Iniciar la carga al abrir la página
window.onload = inicializarModelo;