using System;
using System.Collections.Generic;
using System.Linq;
using ActivationTypes = ANN.Net.Abstractions.Enums.ActivationTypes;

namespace NEAT.Net.HyperNeat
{
    /// <summary>
    /// Nodes of a substrate that share a role (inputs, one hidden layer or outputs), each at a position in space
    /// </summary>
    public sealed class SubstrateLayer
    {
        public SubstrateLayer(IEnumerable<float[]> positions, ActivationTypes? activation = null)
        {
            ArgumentNullException.ThrowIfNull(positions);

            float[][] copies = positions.Select(x => (float[])x?.Clone()).ToArray();
            if (copies.Any(x => x == null)) throw new ArgumentException("A position is missing", nameof(positions));

            Positions = copies;
            if (Positions.Count == 0) throw new ArgumentException("A layer needs at least one node", nameof(positions));
            Activation = activation;
        }

        /// <summary>
        /// Coordinates of every node; all nodes of a substrate have the same number of coordinates
        /// </summary>
        public IReadOnlyList<float[]> Positions { get; }

        /// <summary>
        /// Activation of the nodes of the layer; null for the default of the substrate for their role
        /// </summary>
        public ActivationTypes? Activation { get; }

        public int Count => Positions.Count;

        /// <summary>
        /// <paramref name="count"/> nodes spread evenly along x from -1 to 1 (one node sits at 0), followed by the
        /// coordinates <paramref name="other"/>, for example the y of the layer
        /// </summary>
        public static SubstrateLayer Line(int count, ActivationTypes? activation = null, params float[] other)
        {
            if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count), count, "Must be positive");
            other ??= Array.Empty<float>();

            return new SubstrateLayer(Enumerable.Range(0, count).Select(i => new[] { Spread(i, count) }.Concat(other).ToArray()), activation);
        }

        /// <summary>
        /// <paramref name="columns"/> × <paramref name="rows"/> nodes on a grid from -1 to 1 in x and y, row by row,
        /// followed by the coordinates <paramref name="other"/>, for example the z of the layer
        /// </summary>
        public static SubstrateLayer Grid(int columns, int rows, ActivationTypes? activation = null, params float[] other)
        {
            if (columns <= 0) throw new ArgumentOutOfRangeException(nameof(columns), columns, "Must be positive");
            if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows), rows, "Must be positive");
            other ??= Array.Empty<float>();

            return new SubstrateLayer(from y in Enumerable.Range(0, rows)
                                      from x in Enumerable.Range(0, columns)
                                      select new[] { Spread(x, columns), Spread(y, rows) }.Concat(other).ToArray(),
                                      activation);
        }

        private static float Spread(int index, int count)
        {
            return count == 1 ? 0 : -1 + (2f * index / (count - 1));
        }
    }
}
