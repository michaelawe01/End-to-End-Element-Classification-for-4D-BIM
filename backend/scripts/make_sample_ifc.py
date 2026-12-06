"""Builds a tiny synthetic IFC model purely for local testing of the
BuvisDataExtractor extraction pipeline - no network access required.

Supports three schema variants to exercise ingestion/extraction across the
IFC version range BuvisDataExtractor needs to classify:
  - IFC2X3 / IFC4: classic site/building/storey + a wall, window, slab,
    column, beam, pile and door (same layout, different schema).
  - IFC4X3: site/facility(IfcBridge)/facility-part containment instead of
    building/storey, plus an infrastructure element (IfcKerb), to verify the
    hierarchy extractor's IFC4.3 facility fallback (see
    app/extraction/hierarchy.py)."""

import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.geometry
import ifcopenshell.api.owner
import ifcopenshell.api.project
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit


def build(path: str, schema: str = "IFC4"):
    f = ifcopenshell.api.project.create_file(version=schema)
    if schema == "IFC2X3":
        # IFC2X3's IfcOwnerHistory requires a pre-existing person/org/app -
        # IFC4+ can synthesize sensible defaults automatically.
        person = ifcopenshell.api.owner.add_person(f)
        org = ifcopenshell.api.owner.add_organisation(f)
        ifcopenshell.api.owner.add_person_and_organisation(f, person=person, organisation=org)
        ifcopenshell.api.owner.add_application(f)
    project = ifcopenshell.api.root.create_entity(f, ifc_class="IfcProject", name="BuvisDataExtractor Sample Project")
    ifcopenshell.api.unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    context = ifcopenshell.api.context.add_context(f, context_type="Model")
    body = ifcopenshell.api.context.add_context(
        f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=context
    )

    site = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSite", name="Site")

    if schema == "IFC4X3":
        top = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBridge", name="Bridge-01")
        container = ifcopenshell.api.root.create_entity(f, ifc_class="IfcFacilityPart", name="Deck")
    else:
        top = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuilding", name="Building A")
        container = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuildingStorey", name="Level 1")
        container.Elevation = 0.0

    ifcopenshell.api.aggregate.assign_object(f, products=[site], relating_object=project)
    ifcopenshell.api.aggregate.assign_object(f, products=[top], relating_object=site)
    ifcopenshell.api.aggregate.assign_object(f, products=[container], relating_object=top)

    def place(el, x, y, z):
        matrix = [[1.0, 0, 0, x], [0, 1.0, 0, y], [0, 0, 1.0, z], [0, 0, 0, 1.0]]
        ifcopenshell.api.geometry.edit_object_placement(f, product=el, matrix=matrix)
        ifcopenshell.api.spatial.assign_container(f, products=[el], relating_structure=container)

    def box_element(ifc_class, name, x, y, z, length, thickness, height):
        el = ifcopenshell.api.root.create_entity(f, ifc_class=ifc_class, name=name)
        rep = ifcopenshell.api.geometry.add_wall_representation(
            f, context=body, length=length, height=height, thickness=thickness
        )
        ifcopenshell.api.geometry.assign_representation(f, product=el, representation=rep)
        place(el, x, y, z)
        return el

    if schema == "IFC4X3":
        box_element("IfcKerb", "Kerb-01", 0, 0, 0, 4.0, 0.2, 0.3)
        box_element("IfcPavement", "Pavement-01", 0, 0, 0.3, 4.0, 4.0, 0.2)
        box_element("IfcDeepFoundation", "Pile-01", 6, 0, -3.0, 0.4, 0.4, 3.0)
    else:
        box_element("IfcWall", "Wall-01", 0, 0, 0, 4.0, 0.2, 3.0)
        box_element("IfcSlab", "Slab-01", 0, 0, 3.0, 4.0, 4.0, 0.2)
        box_element("IfcColumn", "Column-01", 5, 0, 0, 0.3, 0.3, 3.0)
        box_element("IfcBeam", "Beam-01", 5, 1, 3.0, 0.3, 0.3, 2.0)
        box_element("IfcPile", "Pile-01", 6, 0, -3.0, 0.4, 0.4, 3.0)
        box_element("IfcDoor", "Door-01", 1.0, 0.0, 0.0, 0.9, 0.05, 2.1)
        box_element("IfcWindow", "Window-01", 2.5, 0.0, 1.0, 1.2, 0.05, 1.2)

    f.write(path)
    print(f"wrote {path} ({schema}), elements:", len(f.by_type("IfcElement")))


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    out_path = args[0] if len(args) > 0 else "sample.ifc"
    schema_arg = args[1] if len(args) > 1 else "IFC4"
    build(out_path, schema_arg)
