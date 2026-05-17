from django import forms

from .models import Radiografia


class RadiografiaForm(forms.ModelForm):
    bbox = forms.CharField(
        required=False,
        help_text="Bounding box opcional: x1,y1,x2,y2",
        widget=forms.TextInput(attrs={"placeholder": "50,50,400,400"}),
    )

    class Meta:
        model = Radiografia
        fields = ["imagen", "region", "etiqueta_real"]

    def clean_bbox(self):
        raw = self.cleaned_data.get("bbox", "").strip()
        if not raw:
            return None
        try:
            coords = [int(x) for x in raw.split(",")]
        except ValueError as exc:
            raise forms.ValidationError("Formato esperado: 4 enteros separados por comas") from exc
        if len(coords) != 4:
            raise forms.ValidationError("Hacen falta exactamente 4 valores")
        return coords
