from django.contrib import admin

from .models import MascaraSegmentacion, PrediccionGemini, Radiografia


@admin.register(Radiografia)
class RadiografiaAdmin(admin.ModelAdmin):
    list_display = ("id", "region", "etiqueta_real", "subida_en")
    list_filter = ("region", "etiqueta_real")


@admin.register(MascaraSegmentacion)
class MascaraSegmentacionAdmin(admin.ModelAdmin):
    list_display = ("id", "radiografia", "dice_aprox", "generada_en")


@admin.register(PrediccionGemini)
class PrediccionGeminiAdmin(admin.ModelAdmin):
    list_display = ("id", "radiografia", "etiqueta_predicha", "confianza", "creada_en")
    list_filter = ("etiqueta_predicha",)
