"""QGIS styles (QML) embedded into GeoPackages via the `layer_styles` table, so layers open
pre-styled in QGIS (and written as .qml sidecars for other workflows)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from xml.sax.saxutils import escape

_FILL = """<symbol type="fill" name="{name}" alpha="{alpha}" clip_to_extent="1" force_rhr="0">
 <layer class="SimpleFill" enabled="1" locked="0" pass="0"><Option type="Map">
  <Option name="color" type="QString" value="{fill}"/>
  <Option name="outline_color" type="QString" value="{outline}"/>
  <Option name="outline_width" type="QString" value="{width}"/>
  <Option name="outline_width_unit" type="QString" value="MM"/>
  <Option name="style" type="QString" value="{style}"/>
 </Option></layer></symbol>"""


def rule_qml(rules: list[tuple[str, str, str, str]], label_field: str | None = None) -> str:
    """rules: (label, filter_expression, fill_rgba, outline_rgba)."""
    rule_xml, sym_xml = [], []
    for i, (label, flt, fill, outline) in enumerate(rules):
        rule_xml.append(f'<rule key="r{i}" symbol="{i}" label="{escape(label)}" filter="{escape(flt, {chr(34): "&quot;"})}"/>')
        style = "no" if fill == "none" else "solid"
        sym_xml.append(_FILL.format(name=i, alpha="0.6", fill=fill if fill != "none" else "0,0,0,0",
                                    outline=outline, width="0.4", style=style))
    labeling = ""
    if label_field:
        labeling = f"""<labeling type="simple"><settings calloutType="simple">
  <text-style fieldName="{label_field}" fontSize="7" textColor="20,20,20,255" fontFamily="Sans Serif"/>
  <text-buffer bufferDraw="1" bufferSize="0.7" bufferColor="255,255,255,255"/>
  <placement placement="1"/><rendering scaleVisibility="1" scaleMin="0" scaleMax="2500"/>
 </settings></labeling>"""
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology|Labeling">
 <renderer-v2 type="RuleRenderer" symbollevels="0" enableorderby="0" forceraster="0">
  <rules key="root">{''.join(rule_xml)}</rules>
  <symbols>{''.join(sym_xml)}</symbols>
 </renderer-v2>
 {labeling}
</qgis>"""


REVIEW_STALLS_QML = rule_qml([
    ("Occluded by vehicle (divider inferred)", "\"status\" = 'OCCLUDED_BY_VEHICLE'", "255,140,0,255", "120,60,0,255"),
    ("Faded / shadow (divider inferred)", "\"status\" = 'INFERRED_FADED'", "255,220,0,255", "120,100,0,255"),
    ("Visible but low confidence", "\"status\" = 'VISIBLE'", "230,40,40,255", "120,0,0,255"),
], label_field="confidence")

STALLS_QML = rule_qml([
    ("confidence >= 0.95", "\"confidence\" >= 0.95", "26,152,80,255", "10,60,30,255"),
    ("0.85 - 0.95", "\"confidence\" >= 0.85 AND \"confidence\" < 0.95", "145,207,96,255", "40,80,20,255"),
    ("< 0.85 (review)", "\"confidence\" < 0.85", "215,48,39,255", "100,0,0,255"),
], label_field="stall_id")

LOTS_QML = rule_qml([
    ("Needs review", "\"needs_review\" = 1", "none", "230,40,40,255"),
    ("OK", "\"needs_review\" = 0", "none", "30,120,230,255"),
])

VEHICLES_QML = rule_qml([("Vehicle", "1=1", "60,60,200,255", "20,20,90,255")])


def embed_style(gpkg: Path, layer: str, qml: str, geom_col: str = "geom") -> None:
    con = sqlite3.connect(gpkg)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT(256), f_table_schema TEXT(256),
            f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT,
            styleSLD TEXT, useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30),
            update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("""INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier)
                       VALUES ('layer_styles', 'attributes', 'layer_styles')""")
        con.execute("DELETE FROM layer_styles WHERE f_table_name=? AND styleName=?", (layer, layer))
        con.execute("""INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name,
                       f_geometry_column, styleName, styleQML, styleSLD, useAsDefault, description, owner)
                       VALUES ('', '', ?, ?, ?, ?, '', 1, 'stallmapper default', 'stallmapper')""",
                    (layer, geom_col, layer, qml))
        con.commit()
    finally:
        con.close()
    (gpkg.parent / f"{gpkg.stem}.{layer}.qml").write_text(qml, encoding="utf-8")
