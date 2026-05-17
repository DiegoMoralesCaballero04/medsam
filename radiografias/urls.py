from django.urls import path

from . import views

app_name = "radiografias"

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("subir/", views.subir_radiografia, name="subir"),
    path("<int:pk>/", views.detalle_radiografia, name="detalle"),
    path("<int:pk>/segmentar/", views.segmentar, name="segmentar"),
    path("<int:pk>/clasificar/", views.clasificar, name="clasificar"),
    path("metricas/", views.metricas, name="metricas"),
]
