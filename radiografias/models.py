"""Modelos de datos: radiografía, máscara MedSAM y predicción Gemini."""
from django.db import models


class Radiografia(models.Model):
    REGION_CHOICES = [
        ("mano", "Mano"),
        ("pie", "Pie"),
        ("torax", "Tórax"),
        ("otro", "Otro"),
    ]

    imagen = models.ImageField(upload_to="raw/")
    region = models.CharField(max_length=10, choices=REGION_CHOICES, default="mano")
    etiqueta_real = models.BooleanField(
        null=True,
        blank=True,
        help_text="Ground truth: ¿está correctamente posicionada?",
    )
    subida_en = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Radiografía #{self.pk} ({self.region})"


class MascaraSegmentacion(models.Model):
    radiografia = models.OneToOneField(
        Radiografia, on_delete=models.CASCADE, related_name="mascara"
    )
    mascara = models.ImageField(upload_to="masks/")
    bbox = models.JSONField(
        help_text="[x1, y1, x2, y2] usado como prompt para MedSAM",
        null=True,
        blank=True,
    )
    puntos = models.JSONField(
        help_text="Lista de puntos [[x, y, label], ...] como prompt alternativo",
        null=True,
        blank=True,
    )
    dice_aprox = models.FloatField(
        null=True,
        blank=True,
        help_text="Dice score si hay máscara de referencia",
    )
    generada_en = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Máscara de {self.radiografia}"


class PrediccionGemini(models.Model):
    radiografia = models.ForeignKey(
        Radiografia, on_delete=models.CASCADE, related_name="predicciones"
    )
    prompt = models.TextField()
    respuesta_cruda = models.TextField()
    etiqueta_predicha = models.BooleanField(
        help_text="Interpretación binaria de la respuesta de Gemini"
    )
    confianza = models.FloatField(null=True, blank=True)
    creada_en = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-creada_en"]

    def __str__(self):
        return f"Predicción Gemini de {self.radiografia}"
