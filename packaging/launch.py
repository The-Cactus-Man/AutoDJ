"""Entry point for the frozen (PyInstaller) build."""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from autodj.gui.app import main
    main()
