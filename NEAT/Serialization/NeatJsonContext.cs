using System.Text.Json.Serialization;

namespace NEAT.Net.Serialization
{
    /// <summary>
    /// JSON code for genome and checkpoint files, generated when the library is compiled: saving and loading use no
    /// reflection, so they also work in trimmed and native (ahead-of-time compiled) applications. The options are those
    /// of the files written before, so the JSON is the same and old files load
    /// </summary>
    [JsonSourceGenerationOptions(
        WriteIndented = true,
        PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        UseStringEnumConverter = true)]
    [JsonSerializable(typeof(GenomeFileDocument))]
    [JsonSerializable(typeof(CheckpointDocument))]
    internal sealed partial class NeatJsonContext : JsonSerializerContext
    {
    }
}
