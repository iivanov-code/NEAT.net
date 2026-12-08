using System.Runtime.InteropServices;

namespace NEAT.Net.HyperNeat
{
    /// <summary>
    /// Every node of layer <paramref name="From"/> is connected to every node of layer <paramref name="To"/>
    /// </summary>
    /// <param name="From">Index of the source layer</param>
    /// <param name="To">Index of the target layer, greater than <paramref name="From"/></param>
    [StructLayout(LayoutKind.Auto)]
    public readonly record struct SubstrateConnection(int From, int To);
}
