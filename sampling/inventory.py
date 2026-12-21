"""Look only at file headers and source metadata, before retrieving any signal arrays."""

import requests, sys

BASE = "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/files/vault/AstroDataCitationDOI/CISTI.CANFAR/23.0029/data/beamformed_files/"


def main():
    with requests.Session() as session:
        for name in [
            "FRB20181231C_24366209_beamformed.h5",
            "FRB20190102A_24510924_beamformed.h5",
            "FRB20181213A_22310619_beamformed.h5",
        ]:
            with session.get(
                BASE + name,
                headers={"Range": "bytes=0-2047", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(12, 35),
            ) as res:
                print(
                    name,
                    res.status_code,
                    {
                        k: res.headers.get(k)
                        for k in (
                            "content-length",
                            "Content-Range",
                            "Accept-Ranges",
                            "Content-Type",
                            "etag",
                        )
                    },
                )
                if res.status_code == 206 and res.headers.get(
                    "Content-Range", ""
                ).startswith("bytes 0-2047/"):
                    chunk = res.raw.read(2048)
                    print(len(chunk), chunk[:8] == b"\x89HDF\r\n\x1a\n")


if __name__ == "__main__":
    main()
