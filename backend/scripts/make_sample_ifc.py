"""Builds a tiny synthetic IFC4 model (site/building/storey + a wall, a
window, a slab, a column, a beam and a door) purely for local testing of the
buvisdata extraction pipeline - no network access required."""

import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.geometry
import ifcopenshell.api.project
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit


def build(path: str):
    f = ifcopenshell.api.project.create_file(version="IFC4")
    project = ifcopenshell.api.root.create_entity(f, ifc_class="IfcProject", name="Buvisdata Sample Project")
    ifcopenshell.api.unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    context = ifcopenshell.api.context.add_context(f, context_type="Model")
    body = ifcopenshell.api.context.add_context(
        f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=context
    )

    site = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuilding", name="Building A")
    storey = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuildingStorey", name="Level 1")
    storey.Elevation = 0.0

    ifcopenshell.api.aggregate.assign_object(f, products=[site], relating_object=project)
    ifcopenshell.api.aggregate.assign_object(f, products=[building], relating_object=site)
    ifcopenshell.api.aggregate.assign_object(f, products=[storey], relating_object=building)

    def place(el, x, y, z):
        matrix = [[1.0, 0, 0, x], [0, 1.0, 0, y], [0, 0, 1.0, z], [0, 0, 0, 1.0]]
        ifcopenshell.api.geometry.edit_object_placement(f, product=el, matrix=matrix)
        ifcopenshell.api.spatial.assign_container(f, products=[el], relating_structure=storey)

    def box_element(ifc_class, name, x, y, z, length, thickness, height):
        el = ifcopenshell.api.root.create_entity(f, ifc_class=ifc_class, name=name)
        rep = ifcopenshell.api.geometry.add_wall_representation(
            f, context=body, length=length, height=height, thickness=thickness
        )
        ifcopenshell.api.geometry.assign_representation(f, product=el, representation=rep)
        place(el, x, y, z)
        return el

    box_element("IfcWall", "Wall-01", 0, 0, 0, 4.0, 0.2, 3.0)
    box_element("IfcSlab", "Slab-01", 0, 0, 3.0, 4.0, 4.0, 0.2)
    box_element("IfcColumn", "Column-01", 5, 0, 0, 0.3, 0.3, 3.0)
    box_element("IfcBeam", "Beam-01", 5, 1, 3.0, 0.3, 0.3, 2.0)
    box_element("IfcPile", "Pile-01", 6, 0, -3.0, 0.4, 0.4, 3.0)

    box_element("IfcDoor", "Door-01", 1.0, 0.0, 0.0, 0.9, 0.05, 2.1)
    box_element("IfcWindow", "Window-01", 2.5, 0.0, 1.0, 1.2, 0.05, 1.2)

    f.write(path)
    print("wrote", path, "elements:", len(f.by_type("IfcElement")))


if __name__ == "__main__":
    import sys

    build(sys.argv[1] if len(sys.argv) > 1 else "sample.ifc")
