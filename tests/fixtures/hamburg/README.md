# Hamburg fixtures

Recorded 2026-12-12 with curl; `_source` objects trimmed (datasets reduced to md_name/description/keywords, description cut).

```
curl -s 'https://geodienste.hamburg.de/layers/_search?q=id:753'   # layers_wfs_hits.json (list of the two _source objects)
curl -s 'https://geodienste.hamburg.de/layers/_search?q=id:12868'
curl -s 'https://geodienste.hamburg.de/MRH_WFS_Erreichbarkeitsanalysen_Soziale_Infrastruktur?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetCapabilities'   # wfs_capabilities_deegree.xml, trimmed to 2 FeatureTypes
```

`wfs_capabilities_deegree.xml` is the service of layer 16432 (a travel-time grid, kept only as capabilities sample).

The Hamburg WFS hits carry `featureType` and `featureNS` (no `layers`); the namespace prefix
(`de.hh.up`) is declared on the `Name` element in the deegree capabilities.

`../hamburg_test_portal_layer_ids.json` (CHAT-50): all layer ids (30, incl. base maps, group members and `27764`) of the `layerConfig` (`baselayer` and `subjectlayer` elements, id lists flattened, in order) of the Hamburg test portal `chat_with_your_map_portal/config.json`.
