using System.Collections.Generic;
using DwgSketch.Core;
using DwgSketch.Core.Json;
using Xunit;

namespace DwgSketch.Core.Tests;

public class RasterTransformTests
{
    [Fact]
    public void TopLeftAndBottomRight_Unrotated()
    {
        var t = new RasterTransform(new Point3(10, 20, 0), new Point3(100, 0, 0), new Point3(0, 50, 0), 200, 100);
        Assert.Equal(new Point3(10, 70, 0), t.ToWcs(0, 0));
        Assert.Equal(new Point3(110, 20, 0), t.ToWcs(200, 100));
    }

    [Fact]
    public void Rotated90()
    {
        // U смотрит вверх, V — влево
        var t = new RasterTransform(new Point3(0, 0, 0), new Point3(0, 100, 0), new Point3(-50, 0, 0), 100, 50);
        Point3 p = t.ToWcs(100, 0); // правый верх → U целиком + V целиком
        Assert.Equal(-50, p.X, 9);
        Assert.Equal(100, p.Y, 9);
    }

    [Fact]
    public void NonUniformScaleAndMirror()
    {
        var t = new RasterTransform(new Point3(0, 0, 0), new Point3(-300, 0, 0), new Point3(0, 10, 0), 300, 100);
        Point3 p = t.ToWcs(150, 50);
        Assert.Equal(-150, p.X, 9);
        Assert.Equal(5, p.Y, 9);
    }

    [Fact]
    public void ClipPointConvention()
    {
        var t = new RasterTransform(new Point3(0, 0, 0), new Point3(1, 0, 0), new Point3(0, 1, 0), 100, 80);
        Assert.Equal(new Point2(0, 80), t.ClipPointToEngine(-0.5, -0.5)); // левый нижний угол
        Assert.Equal(new Point2(100, 0), t.ClipPointToEngine(99.5, 79.5)); // правый верхний
    }

    [Fact]
    public void PlanarCheck()
    {
        Assert.False(new RasterTransform(default, new Point3(1, 0, 1), new Point3(0, 1, 0), 1, 1).IsPlanarXY);
    }
}

public class ClipperTests
{
    private static readonly Point2[] Square = { new(0, 0), new(10, 0), new(10, 10), new(0, 10) };

    [Fact]
    public void CrossingLineIsCut()
    {
        var res = PolylineClipper.Clip(new[] { new Point2(-5, 5), new Point2(15, 5) }, Square);
        Assert.Single(res);
        Assert.Equal(new Point2(0, 5), res[0][0]);
        Assert.Equal(new Point2(10, 5), res[0][1]);
    }

    [Fact]
    public void OutsideLineVanishes() =>
        Assert.Empty(PolylineClipper.Clip(new[] { new Point2(20, 0), new Point2(30, 5) }, Square));

    [Fact]
    public void InsideLineKept()
    {
        var res = PolylineClipper.Clip(new[] { new Point2(1, 1), new Point2(5, 5), new Point2(9, 1) }, Square);
        Assert.Single(res);
        Assert.Equal(3, res[0].Count);
    }

    [Fact]
    public void ConcavePolygonGivesTwoPieces()
    {
        // «П»-образный полигон: линия на y=5 пересекает две ножки
        Point2[] u = { new(0, 0), new(10, 0), new(10, 10), new(7, 10), new(7, 3), new(3, 3), new(3, 10), new(0, 10) };
        var res = PolylineClipper.Clip(new[] { new Point2(-1, 5), new Point2(11, 5) }, u);
        Assert.Equal(2, res.Count);
    }
}

public class ResultTests
{
    private const string Json = """
    {"schemaVersion":1,"engineVersion":"0.1.0","image":{"width":100,"height":50,"source":"a.jpg"},"style":"engrave",
     "layers":[{"id":"contour","polylines":[[[0,0],[10,10]],[[1,1]]]},{"id":"hatch_1","polylines":[[[0,0],[5,5],[9,9]]]}],
     "stats":{"polylines":2,"vertices":5,"seconds":1.5},"warnings":["w"]}
    """;

    [Fact]
    public void Parses()
    {
        SketchResult r = SketchResult.Parse(Json);
        Assert.Equal(100, r.ImageWidth);
        Assert.Equal(2, r.Layers.Count);
        Assert.Equal(2, r.PolylineCount); // вырожденная полилиния из одной точки отброшена
        Assert.Equal(5, r.VertexCount);
        Assert.Equal("w", r.Warnings[0]);
    }

    [Fact]
    public void RejectsOtherSchema() =>
        Assert.Throws<JsonException>(() => SketchResult.Parse(Json.Replace("\"schemaVersion\":1", "\"schemaVersion\":2")));

    [Fact]
    public void RejectsBadPoint() =>
        Assert.Throws<JsonException>(() => SketchResult.Parse(Json.Replace("[[0,0],[10,10]]", "[[0],[10,10]]")));

    [Fact]
    public void LayerTable()
    {
        Assert.Equal("SKETCH_CONTOUR", SketchLayers.For("contour").Name);
        Assert.Equal("SKETCH_HATCH_2", SketchLayers.For("hatch_2").Name);
        Assert.Equal(7, SketchLayers.For("hatch_2").Color);
    }

    [Fact]
    public void LimitsWarn()
    {
        var pl = new List<IReadOnlyList<Point2>> { new Point2[SketchLimits.MaxVertices + 1] };
        var big = SketchResult.Parse(Json) with { VertexCount = SketchLimits.MaxVertices + 1 };
        Assert.NotNull(SketchLimits.Check(big));
        Assert.Null(SketchLimits.Check(SketchResult.Parse(Json)));
        Assert.NotNull(pl);
    }
}

public class WidthTests
{
    [Fact]
    public void ParsesOptionalWidths()
    {
        const string json = """
        {"schemaVersion":1,"image":{"width":10,"height":10},"layers":[
         {"id":"hatch_1","polylines":[[[0,0],[5,5],[9,9]]],"widths":[[0.1,0.5,0.1]]},
         {"id":"contour","polylines":[[[0,0],[1,1]]]}]}
        """;
        SketchResult r = SketchResult.Parse(json);
        Assert.NotNull(r.Layers[0].Widths);
        Assert.Equal(new[] { 0.1, 0.5, 0.1 }, r.Layers[0].Widths![0]);
        Assert.Null(r.Layers[1].Widths);
    }
}

public class LayerWidthTests
{
    [Fact]
    public void ParsesLayerWidth()
    {
        const string json = """
        {"schemaVersion":1,"image":{"width":10,"height":10},"layers":[
         {"id":"contour","width":1.5,"polylines":[[[0,0],[1,1]]]},{"id":"detail","polylines":[[[0,0],[1,1]]]}]}
        """;
        SketchResult r = SketchResult.Parse(json);
        Assert.Equal(1.5, r.Layers[0].Width);
        Assert.Null(r.Layers[1].Width);
    }
}
