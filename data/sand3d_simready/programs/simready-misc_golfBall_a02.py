import sand3d as s3d


def pebble():
    body = s3d.at(rounded_body(), x=0, y=0, z=0)
    return s3d.assembly("pebble", body)


def rounded_body(d=42.7):
    body = s3d.sphere("body", d=d)
    s3d.material(body, kind="concrete", color="#888888")
    return s3d.group("rounded_body", body)
