import type { ElementFeatures } from "../types";

interface Props {
  features: ElementFeatures;
}

export const GROUPS: { title: string; keys: string[] }[] = [
  {
    title: "1. Geometry (exact)",
    keys: [
      "geom_vertex_count",
      "geom_edge_count",
      "geom_face_count",
      "geom_surface_area",
      "geom_volume",
      "geom_is_watertight",
      "geom_obb_length",
      "geom_obb_width",
      "geom_obb_height",
      "geom_aspect_length_width",
      "geom_aspect_width_height",
      "geom_aspect_length_height",
      "geom_aabb_dx",
      "geom_aabb_dy",
      "geom_aabb_dz",
      "geom_shape_type",
      "geom_orientation",
    ],
  },
  {
    title: "2. Quantities",
    keys: [
      "qto_length",
      "qto_width",
      "qto_height",
      "qto_depth",
      "qto_gross_area",
      "qto_net_area",
      "qto_gross_volume",
      "qto_net_volume",
      "qto_perimeter",
    ],
  },
  {
    title: "3. Properties / material",
    keys: ["material_name", "material_names", "material_layer_count", "material_total_thickness", "psets_json"],
  },
  {
    title: "4. Hierarchy",
    keys: ["storey_name", "building_name", "site_name", "index_in_storey", "storey_elevation", "relative_elevation_in_storey"],
  },
  {
    title: "5. Relationships",
    keys: ["fills_opening", "has_openings", "opening_count", "connection_count"],
  },
  {
    title: "6. Location",
    keys: ["elevation_above_ground", "envelope_fraction_x", "envelope_fraction_y", "envelope_fraction_z"],
  },
  {
    title: "7. Category",
    keys: ["ifc_class", "predefined_type", "object_type", "name"],
  },
  {
    title: "8. Fine geometry (sampled)",
    keys: ["fine_geom_sampled_faces"],
  },
];

export function formatValue(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  if (typeof v === "boolean") return v ? "true" : "false";
  return String(v);
}

export default function FeaturePanel({ features }: Props) {
  return (
    <div className="feature-panel">
      {GROUPS.map((group) => (
        <div key={group.title} className="feature-group">
          <h4>{group.title}</h4>
          <table>
            <tbody>
              {group.keys.map((key) => {
                const value = features[key];
                if (key === "psets_json") {
                  return (
                    <tr key={key}>
                      <td className="feature-key">psets</td>
                      <td className="feature-value">
                        <details>
                          <summary>{value ? "view" : "—"}</summary>
                          {value ? (
                            <pre>{JSON.stringify(JSON.parse(value as string), null, 2)}</pre>
                          ) : null}
                        </details>
                      </td>
                    </tr>
                  );
                }
                return (
                  <tr key={key}>
                    <td className="feature-key">{key.replace(/_/g, " ")}</td>
                    <td className="feature-value">{formatValue(value)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}
