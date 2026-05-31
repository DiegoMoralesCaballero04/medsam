"""Vistas: subir radiografía, lanzar MedSAM, llamar a Gemini y mostrar métricas."""
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.core.files.base import ContentFile
from django.shortcuts import get_object_or_404, redirect, render
from sklearn.metrics import accuracy_score, precision_score, recall_score

from .forms import RadiografiaForm
from .models import MascaraSegmentacion, PrediccionGemini, Radiografia


def dashboard(request):
    radiografias = Radiografia.objects.order_by("-subida_en")[:20]
    return render(request, "radiografias/dashboard.html", {"radiografias": radiografias})


def subir_radiografia(request):
    form = RadiografiaForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        radiografia = form.save()
        bbox = form.cleaned_data.get("bbox")
        if bbox:
            MascaraSegmentacion.objects.create(radiografia=radiografia, bbox=bbox)
        messages.success(request, "Radiografía subida correctamente.")
        return redirect("radiografias:detalle", pk=radiografia.pk)
    return render(request, "radiografias/subir.html", {"form": form})


def detalle_radiografia(request, pk):
    radiografia = get_object_or_404(Radiografia, pk=pk)
    return render(request, "radiografias/detalle.html", {"radiografia": radiografia})


def segmentar(request, pk):
    """Lanza MedSAM sobre la radiografía. Usa bbox almacenada (o por defecto la imagen entera)."""
    radiografia = get_object_or_404(Radiografia, pk=pk)

    # Import perezoso: el módulo carga pesos pesados y tarda en arrancar.
    from medsam_module.segmentation import MedSAMSegmenter

    try:
        segmenter = MedSAMSegmenter.get_instance()
    except FileNotFoundError:
        messages.error(request, "MedSAM no está disponible: falta el checkpoint. Descárgalo con scripts/download_medsam.sh")
        return redirect("radiografias:detalle", pk=pk)

    bbox = None
    if hasattr(radiografia, "mascara") and radiografia.mascara.bbox:
        bbox = radiografia.mascara.bbox

    mask_bytes, dice = segmenter.segment_to_png(
        Path(radiografia.imagen.path),
        bbox=bbox,
    )
    mascara_obj, _ = MascaraSegmentacion.objects.get_or_create(radiografia=radiografia)
    mascara_obj.bbox = bbox
    mascara_obj.dice_aprox = dice
    mascara_obj.mascara.save(
        f"mask_{radiografia.pk}.png", ContentFile(mask_bytes), save=True
    )
    messages.success(request, "Segmentación MedSAM generada.")
    return redirect("radiografias:detalle", pk=pk)


def clasificar(request, pk):
    radiografia = get_object_or_404(Radiografia, pk=pk)

    if not settings.GEMINI_API_KEY:
        messages.error(request, "Falta GEMINI_API_KEY en el entorno.")
        return redirect("radiografias:detalle", pk=pk)

    from gemini_module.classifier import GeminiClassifier
    from gemini_module.prompts import prompt_posicion

    classifier = GeminiClassifier(settings.GEMINI_API_KEY, settings.GEMINI_MODEL)
    prompt = prompt_posicion(radiografia.region)
    try:
        resultado = classifier.classify(Path(radiografia.imagen.path), prompt)
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "ResourceExhausted" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
            messages.error(request, "Cuota diaria de Gemini agotada (límite 20 req/día en free tier). Inténtalo mañana o añade una API key de pago.")
        else:
            messages.error(request, f"Error al clasificar: {exc}")
        return redirect("radiografias:detalle", pk=pk)

    PrediccionGemini.objects.create(
        radiografia=radiografia,
        prompt=prompt,
        respuesta_cruda=resultado["raw"],
        etiqueta_predicha=resultado["label"],
        confianza=resultado.get("confidence"),
    )
    messages.success(request, f"Gemini respondió: {resultado['label']}")
    return redirect("radiografias:detalle", pk=pk)


def metricas(request):
    """Calcula accuracy/precision/recall de Gemini contra el ground truth."""
    pares = (
        PrediccionGemini.objects.exclude(radiografia__etiqueta_real__isnull=True)
        .select_related("radiografia")
        .order_by("radiografia_id", "-creada_en")
    )
    # Una predicción por radiografía (la más reciente)
    vistos = set()
    y_true, y_pred = [], []
    filas = []
    for p in pares:
        if p.radiografia_id in vistos:
            continue
        vistos.add(p.radiografia_id)
        real = int(p.radiografia.etiqueta_real)
        pred = int(p.etiqueta_predicha)
        y_true.append(real)
        y_pred.append(pred)
        filas.append({
            "pk": p.radiografia_id,
            "imagen": p.radiografia.imagen,
            "region": p.radiografia.get_region_display(),
            "real": real,
            "pred": pred,
            "confianza": p.confianza,
            "ok": real == pred,
        })

    if y_true:
        ctx = {
            "n": len(y_true),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "filas": filas,
        }
    else:
        ctx = {"n": 0, "filas": []}
    return render(request, "radiografias/metricas.html", ctx)
