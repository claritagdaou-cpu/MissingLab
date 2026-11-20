"""Entry point: python -m missinglab."""


def main() -> None:
    from missinglab.gui.app import MissingLabApp

    app = MissingLabApp()
    app.mainloop()


if __name__ == "__main__":
    main()
