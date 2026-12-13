using Autodesk.AutoCAD.ApplicationServices;
using Autodesk.AutoCAD.Runtime;

[assembly: ExtensionApplication(typeof(DwgSketch.Acad.Plugin))]
[assembly: CommandClass(typeof(DwgSketch.Acad.SketchCommand))]

namespace DwgSketch.Acad;

/// <summary>Точка входа плагина. При загрузке ничего тяжёлого не делаем.</summary>
public sealed class Plugin : IExtensionApplication
{
    public void Initialize() =>
        Application.DocumentManager.MdiActiveDocument?.Editor.WriteMessage(
            "\nDwgSketch загружен. Команда: DWGSKETCH.\n");

    public void Terminate()
    {
    }
}
