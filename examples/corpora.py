"""Inspect cached research materials without printing any stimuli."""

from funcorg.materials import arithmetic, bigtom, envent, language

__all__ = ["arithmetic", "bigtom", "envent", "language"]

if __name__ == "__main__":
    for reader in (language, arithmetic, bigtom, envent):
        print(reader.__name__, {k: len(v) for k, v in reader().items()})
