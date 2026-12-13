using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace DwgSketch.Core.Json;

/// <summary>Ошибка разбора или неверная структура JSON.</summary>
public sealed class JsonException : Exception
{
    public JsonException(string message)
        : base(message)
    {
    }
}

/// <summary>
/// Узел JSON. Свой минимальный разбор без внешних пакетов: в AutoCAD на .NET Framework 4.8
/// сторонние зависимости (System.Text.Json и её сборки) легко конфликтуют с уже загруженными версиями.
/// </summary>
public abstract class JsonNode
{
    public static JsonNode Parse(string text) => new Parser(text).ParseDocument();

    public string ToJson(bool indented = true)
    {
        var sb = new StringBuilder();
        Write(sb, indented, 0);
        return sb.ToString();
    }

    internal abstract void Write(StringBuilder sb, bool indented, int depth);
}

public sealed class JsonObject : JsonNode
{
    private readonly List<KeyValuePair<string, JsonNode>> _items = new();

    public IEnumerable<KeyValuePair<string, JsonNode>> Items => _items;

    public JsonNode? this[string key]
    {
        get => _items.FirstOrDefault(p => p.Key == key).Value;
        set
        {
            var index = _items.FindIndex(p => p.Key == key);
            if (value is null)
            {
                if (index >= 0)
                {
                    _items.RemoveAt(index);
                }
            }
            else if (index >= 0)
            {
                _items[index] = new KeyValuePair<string, JsonNode>(key, value);
            }
            else
            {
                _items.Add(new KeyValuePair<string, JsonNode>(key, value));
            }
        }
    }

    public bool Has(string key) => _items.Any(p => p.Key == key);

    public string String(string key) => this[key] is JsonString s ? s.Value : throw Missing(key, "строка");

    public string? OptString(string key) => this[key] switch
    {
        JsonString s => s.Value,
        null or JsonNull => null,
        _ => throw Missing(key, "строка"),
    };

    public double Number(string key) => this[key] is JsonNumber n ? n.Value : throw Missing(key, "число");

    public double OptNumber(string key, double fallback) => this[key] switch
    {
        JsonNumber n => n.Value,
        null or JsonNull => fallback,
        _ => throw Missing(key, "число"),
    };

    public bool OptBool(string key, bool fallback) => this[key] switch
    {
        JsonBool b => b.Value,
        null or JsonNull => fallback,
        _ => throw Missing(key, "true/false"),
    };

    public JsonObject Object(string key) => this[key] as JsonObject ?? throw Missing(key, "объект");

    public JsonArray Array(string key) => this[key] as JsonArray ?? throw Missing(key, "массив");

    public JsonArray OptArray(string key) => this[key] as JsonArray ?? new JsonArray();

    public JsonObject OptObject(string key) => this[key] as JsonObject ?? new JsonObject();

    internal override void Write(StringBuilder sb, bool indented, int depth)
    {
        if (_items.Count == 0)
        {
            sb.Append("{}");
            return;
        }

        sb.Append('{');
        for (var i = 0; i < _items.Count; i++)
        {
            if (i > 0)
            {
                sb.Append(',');
            }

            NewLine(sb, indented, depth + 1);
            JsonString.WriteString(sb, _items[i].Key);
            sb.Append(indented ? ": " : ":");
            _items[i].Value.Write(sb, indented, depth + 1);
        }

        NewLine(sb, indented, depth);
        sb.Append('}');
    }

    internal static void NewLine(StringBuilder sb, bool indented, int depth)
    {
        if (indented)
        {
            sb.Append('\n').Append(' ', depth * 2);
        }
    }

    private static JsonException Missing(string key, string expected) =>
        new($"Поле \"{key}\": ожидается {expected}.");
}

public sealed class JsonArray : JsonNode
{
    public JsonArray(IEnumerable<JsonNode>? items = null)
    {
        Items = items?.ToList() ?? new List<JsonNode>();
    }

    public List<JsonNode> Items { get; }

    public IEnumerable<JsonObject> Objects => Items.Select(i => i as JsonObject ?? throw new JsonException("Элемент массива: ожидается объект."));

    internal override void Write(StringBuilder sb, bool indented, int depth)
    {
        if (Items.Count == 0)
        {
            sb.Append("[]");
            return;
        }

        // Массив чисел/строк — в одну строку, объекты — по одному на строку.
        var simple = Items.All(i => i is not JsonObject and not JsonArray);
        sb.Append('[');
        for (var i = 0; i < Items.Count; i++)
        {
            if (i > 0)
            {
                sb.Append(simple && indented ? ", " : ",");
            }

            if (!simple)
            {
                JsonObject.NewLine(sb, indented, depth + 1);
            }

            Items[i].Write(sb, indented, depth + 1);
        }

        if (!simple)
        {
            JsonObject.NewLine(sb, indented, depth);
        }

        sb.Append(']');
    }
}

public sealed class JsonString : JsonNode
{
    public JsonString(string value)
    {
        Value = value;
    }

    public string Value { get; }

    internal static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (var c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }

                    break;
            }
        }

        sb.Append('"');
    }

    internal override void Write(StringBuilder sb, bool indented, int depth) => WriteString(sb, Value);
}

public sealed class JsonNumber : JsonNode
{
    public JsonNumber(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
        {
            throw new JsonException("Число JSON не может быть NaN или бесконечностью.");
        }

        Value = value;
    }

    public double Value { get; }

    internal override void Write(StringBuilder sb, bool indented, int depth) =>
        sb.Append(Value.ToString("R", CultureInfo.InvariantCulture));
}

public sealed class JsonBool : JsonNode
{
    public JsonBool(bool value)
    {
        Value = value;
    }

    public bool Value { get; }

    internal override void Write(StringBuilder sb, bool indented, int depth) => sb.Append(Value ? "true" : "false");
}

public sealed class JsonNull : JsonNode
{
    public static readonly JsonNull Instance = new();

    internal override void Write(StringBuilder sb, bool indented, int depth) => sb.Append("null");
}

/// <summary>Разбор JSON (RFC 8259) рекурсивным спуском. Допускает комментарии // и /* */ (для файлов шаблонов).</summary>
internal sealed class Parser
{
    private readonly string _s;
    private int _i;

    public Parser(string text)
    {
        _s = text;
    }

    public JsonNode ParseDocument()
    {
        var value = ParseValue();
        SkipWhitespace();
        if (_i < _s.Length)
        {
            throw Error("лишние символы после значения");
        }

        return value;
    }

    private JsonNode ParseValue()
    {
        SkipWhitespace();
        if (_i >= _s.Length)
        {
            throw Error("неожиданный конец");
        }

        var c = _s[_i];
        switch (c)
        {
            case '{': return ParseObject();
            case '[': return ParseArray();
            case '"': return new JsonString(ParseString());
            case 't': Expect("true"); return new JsonBool(true);
            case 'f': Expect("false"); return new JsonBool(false);
            case 'n': Expect("null"); return JsonNull.Instance;
            default:
                if (c == '-' || char.IsDigit(c))
                {
                    return ParseNumber();
                }

                throw Error($"неожиданный символ '{c}'");
        }
    }

    private JsonObject ParseObject()
    {
        var obj = new JsonObject();
        _i++;
        SkipWhitespace();
        if (Peek() == '}')
        {
            _i++;
            return obj;
        }

        while (true)
        {
            SkipWhitespace();
            if (Peek() != '"')
            {
                throw Error("ожидается имя поля в кавычках");
            }

            var key = ParseString();
            SkipWhitespace();
            if (Peek() != ':')
            {
                throw Error("ожидается ':'");
            }

            _i++;
            obj[key] = ParseValue();
            SkipWhitespace();
            var c = Peek();
            _i++;
            if (c == '}')
            {
                return obj;
            }

            if (c != ',')
            {
                throw Error("ожидается ',' или '}'");
            }
        }
    }

    private JsonArray ParseArray()
    {
        var arr = new JsonArray();
        _i++;
        SkipWhitespace();
        if (Peek() == ']')
        {
            _i++;
            return arr;
        }

        while (true)
        {
            arr.Items.Add(ParseValue());
            SkipWhitespace();
            var c = Peek();
            _i++;
            if (c == ']')
            {
                return arr;
            }

            if (c != ',')
            {
                throw Error("ожидается ',' или ']'");
            }
        }
    }

    private string ParseString()
    {
        var sb = new StringBuilder();
        _i++;
        while (true)
        {
            if (_i >= _s.Length)
            {
                throw Error("незакрытая строка");
            }

            var c = _s[_i++];
            if (c == '"')
            {
                return sb.ToString();
            }

            if (c != '\\')
            {
                sb.Append(c);
                continue;
            }

            if (_i >= _s.Length)
            {
                throw Error("незакрытая строка");
            }

            var e = _s[_i++];
            switch (e)
            {
                case '"': sb.Append('"'); break;
                case '\\': sb.Append('\\'); break;
                case '/': sb.Append('/'); break;
                case 'b': sb.Append('\b'); break;
                case 'f': sb.Append('\f'); break;
                case 'n': sb.Append('\n'); break;
                case 'r': sb.Append('\r'); break;
                case 't': sb.Append('\t'); break;
                case 'u':
                    if (_i + 4 > _s.Length || !int.TryParse(_s.Substring(_i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var code))
                    {
                        throw Error("неверная последовательность \\u");
                    }

                    sb.Append((char)code);
                    _i += 4;
                    break;
                default:
                    throw Error($"неверная escape-последовательность \\{e}");
            }
        }
    }

    private JsonNumber ParseNumber()
    {
        var start = _i;
        while (_i < _s.Length && "+-0123456789.eE".IndexOf(_s[_i]) >= 0)
        {
            _i++;
        }

        var text = _s.Substring(start, _i - start);
        if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
        {
            throw Error($"неверное число '{text}'");
        }

        return new JsonNumber(value);
    }

    private void Expect(string word)
    {
        if (string.CompareOrdinal(_s, _i, word, 0, word.Length) != 0)
        {
            throw Error($"ожидается {word}");
        }

        _i += word.Length;
    }

    private char Peek() => _i < _s.Length ? _s[_i] : '\0';

    private void SkipWhitespace()
    {
        while (_i < _s.Length)
        {
            var c = _s[_i];
            if (c is ' ' or '\t' or '\r' or '\n' or '﻿')
            {
                _i++;
            }
            else if (c == '/' && _i + 1 < _s.Length && _s[_i + 1] == '/')
            {
                while (_i < _s.Length && _s[_i] != '\n')
                {
                    _i++;
                }
            }
            else if (c == '/' && _i + 1 < _s.Length && _s[_i + 1] == '*')
            {
                var end = _s.IndexOf("*/", _i + 2, StringComparison.Ordinal);
                _i = end < 0 ? _s.Length : end + 2;
            }
            else
            {
                break;
            }
        }
    }

    private JsonException Error(string message)
    {
        var line = 1 + _s.Take(Math.Min(_i, _s.Length)).Count(ch => ch == '\n');
        return new JsonException($"JSON, строка {line}: {message}.");
    }
}
