# Carta 3D · demo

Demo de una carta web para restaurantes: se abre desde un código QR en el celular y muestra cada plato en 3D, con precio, descripción, ingredientes, alérgenos y un botón para pedir.

Piloto: Sushikato (Maipú). Platos de la demo: Kato, Mango Spicy y Crispy Roll.

> Los modelos 3D son rolls de muestra generados por código (`tools/make_rolls.py`), y los precios e ingredientes son de ejemplo. Se reemplazan por los platos reales escaneados (KIRI Engine, exportados en GLB).

## Cómo verla

- Abre `index.html` con un servidor local, por ejemplo `python3 -m http.server` y luego `http://localhost:8000`.
- O actívala con GitHub Pages (Settings → Pages → rama `main`, carpeta `/`).

## Estructura

- `index.html`: la página completa (HTML, CSS y JS).
- `models/`: un `.glb` por plato.
- `img/`: miniaturas de cada plato.
- `vendor/model-viewer.min.js`: visor 3D y realidad aumentada ([model-viewer](https://modelviewer.dev) 4.4.0, licencia Apache 2.0).

## Cambiar un plato

1. Copia el `.glb` nuevo en `models/` (idealmente menos de 5 MB).
2. Edita la lista `dishes` en `index.html`: nombre, precio, descripción, ingredientes y alérgenos.
