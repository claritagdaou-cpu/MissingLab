"""Entry point: python -m missinglab."""
# this is the entry point that python finds once we run 
#python -m missinglab

def main() -> None:

    from missinglab.gui.app import MissingLabApp
#the previous line connects the startup file to app.py 
#where we have defined desktop interface
    app = MissingLabApp() #creating the application window 
    app.mainloop() #keep runnning the application and starting
    #Tkinter's event loop


if __name__ == "__main__":
    main()
#the last one ensures that main() runs.

#so the connection becomes running a command
#start the application __main__.py 
# gui/app.py creates the interface
#io/ and core/ load and analyze the data when requested